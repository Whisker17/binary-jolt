//! Test-only trace of every lane duplex permutation, checked as it streams.
//!
//! Digest separation AC2 requires lanes `16..25` (bytes `[128,200)`) of each
//! permutation input to equal the same lanes of that instance's preceding
//! output: zero for a fresh instance, and the parent's state for a clone.
//! [`trace_permutations`] feeds every instance start, clone, drop, live
//! permutation and prepared proof-of-work candidate to one [`SuffixChecker`],
//! so a write to those lanes between two permutations fails even when the
//! permutation counts agree.

use std::collections::HashMap;
use std::error::Error;
use std::fmt::{Display, Formatter, Result as FmtResult};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};

use super::{permute, RATE};

const CAPACITY: usize = 25 - RATE;

/// One step in the life of a lane duplex instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PermutationEvent {
    /// A new instance starts from the all-zero state.
    Start {
        /// The new instance.
        instance: u64,
    },
    /// A clone starts from its parent's current state.
    Fork {
        /// The cloned instance.
        parent: u64,
        /// The new instance.
        child: u64,
    },
    /// The instance permutes its state and continues from `output`.
    Permute {
        /// The permuted instance.
        instance: u64,
        /// The state the permutation read.
        input: [u64; 25],
        /// The state the permutation wrote.
        output: [u64; 25],
    },
    /// A proof-of-work candidate permuted from the instance's state; the
    /// instance keeps its own state.
    Candidate {
        /// The prepared instance the candidate starts from.
        instance: u64,
        /// The candidate state the permutation read.
        input: [u64; 25],
        /// The state the permutation wrote.
        output: [u64; 25],
    },
    /// The instance is dropped.
    End {
        /// The dropped instance.
        instance: u64,
    },
}

/// A way a trace breaks the capacity-suffix invariant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SuffixViolation {
    /// `Start` or `Fork` reused a live instance.
    DuplicateInstance(u64),
    /// An event named an instance that the trace never started or already dropped.
    UnknownInstance(u64),
    /// A permutation input's lanes `16..25` differ from the preceding output's.
    SuffixWrite {
        /// The permuted instance.
        instance: u64,
        /// Lanes `16..25` of the preceding output, or zero for a fresh instance.
        expected: [u64; CAPACITY],
        /// Lanes `16..25` of the permutation input.
        found: [u64; CAPACITY],
    },
    /// The recorded output is not Keccak-f[1600] of the recorded input.
    WrongOutput(u64),
}

/// Event counts of a trace.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TraceSummary {
    /// Fresh instances.
    pub starts: u64,
    /// Clones.
    pub forks: u64,
    /// Permutations that advanced an instance.
    pub permutations: u64,
    /// Prepared proof-of-work candidates.
    pub candidates: u64,
}

/// Streaming checker of the capacity-suffix invariant.
///
/// It keeps lanes `16..25` of each live instance's preceding output and
/// checks every permutation input against them.
#[derive(Debug, Default)]
pub struct SuffixChecker {
    suffixes: HashMap<u64, [u64; CAPACITY]>,
    summary: TraceSummary,
}

impl SuffixChecker {
    /// Check one event. After a rejected permutation the instance continues
    /// from the recorded output, so one fault yields one violation.
    pub fn observe(&mut self, event: PermutationEvent) -> Result<(), SuffixViolation> {
        match event {
            PermutationEvent::Start { instance } => {
                self.summary.starts += 1;
                self.insert(instance, [0; CAPACITY])
            }
            PermutationEvent::Fork { parent, child } => {
                self.summary.forks += 1;
                let suffix = self.preceding(parent)?;
                self.insert(child, suffix)
            }
            PermutationEvent::Permute {
                instance,
                input,
                output,
            } => {
                self.summary.permutations += 1;
                let checked = self.check(instance, &input, &output);
                if let Some(preceding) = self.suffixes.get_mut(&instance) {
                    *preceding = suffix(&output);
                }
                checked
            }
            PermutationEvent::Candidate {
                instance,
                input,
                output,
            } => {
                self.summary.candidates += 1;
                self.check(instance, &input, &output)
            }
            PermutationEvent::End { instance } => self
                .suffixes
                .remove(&instance)
                .map(drop)
                .ok_or(SuffixViolation::UnknownInstance(instance)),
        }
    }

    /// Counts of every event observed so far, accepted or not.
    pub const fn summary(&self) -> TraceSummary {
        self.summary
    }

    fn insert(&mut self, instance: u64, suffix: [u64; CAPACITY]) -> Result<(), SuffixViolation> {
        match self.suffixes.insert(instance, suffix) {
            Some(_) => Err(SuffixViolation::DuplicateInstance(instance)),
            None => Ok(()),
        }
    }

    fn preceding(&self, instance: u64) -> Result<[u64; CAPACITY], SuffixViolation> {
        self.suffixes
            .get(&instance)
            .copied()
            .ok_or(SuffixViolation::UnknownInstance(instance))
    }

    fn check(
        &self,
        instance: u64,
        input: &[u64; 25],
        output: &[u64; 25],
    ) -> Result<(), SuffixViolation> {
        let expected = self.preceding(instance)?;
        let found = suffix(input);
        if found != expected {
            return Err(SuffixViolation::SuffixWrite {
                instance,
                expected,
                found,
            });
        }
        let mut permuted = *input;
        permute(&mut permuted);
        if permuted != *output {
            return Err(SuffixViolation::WrongOutput(instance));
        }
        Ok(())
    }
}

fn suffix(state: &[u64; 25]) -> [u64; CAPACITY] {
    let mut suffix = [0; CAPACITY];
    for (slot, lane) in suffix.iter_mut().zip(state.iter().skip(RATE)) {
        *slot = *lane;
    }
    suffix
}

/// A permutation trace could not run, or the traced run broke the invariant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TraceError {
    /// Another trace is already recording in this process.
    Active,
    /// The traced run broke the invariant `count` times.
    Violation {
        /// The earliest violation.
        first: SuffixViolation,
        /// All violations in the run.
        count: u64,
    },
}

impl Display for TraceError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> FmtResult {
        match self {
            Self::Active => formatter.write_str("a permutation trace is already recording"),
            Self::Violation { first, count } => {
                write!(
                    formatter,
                    "{count} capacity-suffix violations, first {first:?}"
                )
            }
        }
    }
}

impl Error for TraceError {}

#[derive(Default)]
struct Recording {
    checker: SuffixChecker,
    first: Option<SuffixViolation>,
    violations: u64,
}

static NEXT_INSTANCE: AtomicU64 = AtomicU64::new(0);
static ACTIVE: AtomicBool = AtomicBool::new(false);
static RECORDING: Mutex<Option<Recording>> = Mutex::new(None);

/// Run `f` and check every lane permutation in this process during the call.
///
/// The trace is process-wide because transcripts clone onto worker threads.
/// Run it under a process-per-test runner such as nextest: a concurrent test
/// in the same process adds its own instances, and an instance created before
/// the call and used during it is reported as unknown.
pub fn trace_permutations<R>(f: impl FnOnce() -> R) -> Result<(R, TraceSummary), TraceError> {
    {
        let mut recording = RECORDING.lock().unwrap_or_else(PoisonError::into_inner);
        if recording.is_some() {
            return Err(TraceError::Active);
        }
        *recording = Some(Recording::default());
    }
    ACTIVE.store(true, Ordering::Release);
    let mut guard = StopOnUnwind { armed: true };
    let result = f();
    let recording = stop();
    guard.armed = false;
    let recording = recording.ok_or(TraceError::Active)?;
    match recording.first {
        Some(first) => Err(TraceError::Violation {
            first,
            count: recording.violations,
        }),
        None => Ok((result, recording.checker.summary())),
    }
}

fn stop() -> Option<Recording> {
    ACTIVE.store(false, Ordering::Release);
    RECORDING
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .take()
}

struct StopOnUnwind {
    armed: bool,
}

impl Drop for StopOnUnwind {
    fn drop(&mut self) {
        if self.armed {
            drop(stop());
        }
    }
}

pub(super) fn active() -> bool {
    ACTIVE.load(Ordering::Acquire)
}

fn record(events: impl IntoIterator<Item = PermutationEvent>) {
    if !active() {
        return;
    }
    let mut recording = RECORDING.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(recording) = recording.as_mut() {
        for event in events {
            if let Err(violation) = recording.checker.observe(event) {
                recording.violations += 1;
                if recording.first.is_none() {
                    recording.first = Some(violation);
                }
            }
        }
    }
}

/// Trace identity of one lane instance. Creating, cloning and dropping it
/// record their events; it takes no part in state equality.
#[derive(Debug)]
pub(super) struct TraceId(u64);

impl TraceId {
    pub(super) fn permuted(&self, input: [u64; 25], output: [u64; 25]) {
        record([PermutationEvent::Permute {
            instance: self.0,
            input,
            output,
        }]);
    }

    #[cfg(feature = "prover-grinding")]
    pub(super) fn candidate(&self, input: [u64; 25], output: [u64; 25]) {
        record([PermutationEvent::Candidate {
            instance: self.0,
            input,
            output,
        }]);
    }

    /// Record each column of a lane-sliced candidate permutation.
    #[cfg(all(feature = "prover-grinding", feature = "arch"))]
    pub(super) fn candidates<const V: usize>(
        &self,
        input: &[[u64; V]; 25],
        output: &[[u64; V]; 25],
    ) {
        record(
            columns(input)
                .into_iter()
                .zip(columns(output))
                .map(|(input, output)| PermutationEvent::Candidate {
                    instance: self.0,
                    input,
                    output,
                }),
        );
    }
}

#[cfg(all(feature = "prover-grinding", feature = "arch"))]
fn columns<const V: usize>(state: &[[u64; V]; 25]) -> [[u64; 25]; V] {
    let mut columns = [[0; 25]; V];
    for (lane, words) in state.iter().enumerate() {
        for (column, &word) in columns.iter_mut().zip(words) {
            if let Some(slot) = column.get_mut(lane) {
                *slot = word;
            }
        }
    }
    columns
}

impl Default for TraceId {
    fn default() -> Self {
        let instance = NEXT_INSTANCE.fetch_add(1, Ordering::Relaxed);
        record([PermutationEvent::Start { instance }]);
        Self(instance)
    }
}

impl Clone for TraceId {
    fn clone(&self) -> Self {
        let child = NEXT_INSTANCE.fetch_add(1, Ordering::Relaxed);
        record([PermutationEvent::Fork {
            parent: self.0,
            child,
        }]);
        Self(child)
    }
}

impl Drop for TraceId {
    fn drop(&mut self) {
        record([PermutationEvent::End { instance: self.0 }]);
    }
}

impl PartialEq for TraceId {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Eq for TraceId {}

#[cfg(test)]
mod tests;
