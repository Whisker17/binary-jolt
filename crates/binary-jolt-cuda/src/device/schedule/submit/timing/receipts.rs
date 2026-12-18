//! Exclusive times for one pass, after calibrating each clock to the same wall origin.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::ops::Range;

use binary_jolt_verifier::{continuation::Role, HashSuite};
use thiserror::Error;

pub mod guards;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Session<'a> {
    pub run: &'a str,
    pub sha: [u8; 20],
    pub device: u32,
    pub suite: HashSuite,
    pub workload: &'a str,
    pub cut: u32,
    pub role: Role,
    pub route: &'a str,
    pub generation: u64,
    pub pass: u32,
    pub warm: bool,
    pub diagnostic: bool,
    pub model_version: u32,
}

impl Session<'_> {
    pub fn sha_hex(&self) -> String {
        let mut hex = String::with_capacity(40);
        for byte in self.sha {
            let _ = write!(hex, "{byte:02x}");
        }
        hex
    }

    pub const fn suite_name(&self) -> &'static str {
        match self.suite {
            HashSuite::Sha3_256 => "sha3_256",
            HashSuite::Keccak256 => "keccak256",
        }
    }

    pub const fn role_name(&self) -> &'static str {
        match self.role {
            Role::Single => "single",
            Role::First => "first",
            Role::Middle => "middle",
            Role::Last => "last",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Clock {
    HostThread(u64),
    DeviceStream(u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Key<'a> {
    pub clock: Clock,
    pub invocation: u64,
    pub node: u64,
    pub part: u32,
    pub group: &'a str,
    pub operation: &'a str,
    pub occurrence: u32,
    pub oracle: u64,
    pub completion: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Work {
    pub capacity: u64,
    pub count: u64,
    pub bytes: u64,
}

/// Running device memory peaks captured during an audited run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramSummary {
    pub baseline_used_bytes: u64,
    pub peak_live_arena_bytes: u64,
    pub max_used_bytes: u64,
    pub max_out_of_arena_bytes: u64,
    pub vram_samples: u64,
}

/// Additional unrounded limit checked against the same exclusive interval.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Guard {
    pub name: &'static str,
    pub predicted_ms: f64,
    pub limit_ms: f64,
}

impl Guard {
    pub fn from_forecast(name: &'static str, predicted_ms: f64) -> Self {
        Self {
            name,
            predicted_ms,
            limit_ms: 2.0 * predicted_ms,
        }
    }

    pub fn within_limit(self, exclusive_ns: u64) -> bool {
        (exclusive_ns as f64) <= self.limit_ms * 1e6
    }

    fn is_valid(self, absent: bool) -> bool {
        self.predicted_ms >= 0.0
            && self.limit_ms >= 0.0
            && (self.limit_ms * 1e6).is_finite()
            && self.predicted_ms.is_finite()
            && (!absent || (self.predicted_ms == 0.0 && self.limit_ms == 0.0))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Declaration<'a> {
    pub key: Key<'a>,
    /// Direct enclosing completion on the same clock. Siblings never overlap.
    pub parent: Option<u64>,
    pub work: Option<Work>,
    pub predicted_ms: f64,
    /// Independent historical or tighter limits evaluated on this same interval.
    pub guards: &'a [Guard],
}

#[derive(Clone, Debug)]
pub struct Measurement {
    pub ns: Range<u64>,
    pub work: Work,
    pub trials: u64,
    pub cache_hits: u64,
    pub fences: u64,
    /// Simultaneously live allocations and total device use, in bytes.
    pub device_peaks: Option<(u64, u64)>,
}

#[derive(Clone, Debug)]
pub struct Receipt<'a> {
    pub session: Session<'a>,
    pub key: Key<'a>,
    /// None is an explicit absence, distinct from a missing receipt.
    pub measurement: Option<Measurement>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum Invalid {
    #[error("receipt session metadata mismatch")]
    Session,
    #[error("duplicate completion {0}")]
    Duplicate(u64),
    #[error("missing completion {0}")]
    Missing(u64),
    #[error("unknown completion {0}")]
    Unknown(u64),
    #[error("invalid work counters for completion {0}")]
    Work(u64),
    #[error("invalid forecast or guard for completion {0}")]
    Forecast(u64),
    #[error("out-of-order completion {0}")]
    Order(u64),
    #[error("invalid or overlapping interval for completion {0}")]
    Interval(u64),
    #[error("exclusive timing arithmetic overflow")]
    Overflow,
    #[error("empty wall interval")]
    Wall,
    #[error("unexplained wall gap of {0} ns")]
    Gap(u64),
}

#[derive(Clone, Copy, Debug)]
pub struct Charge {
    pub outer_ns: u64,
    pub deducted_ns: u64,
    pub exclusive_ns: u64,
    pub predicted_ms: f64,
    pub limit_ms: f64,
    pub within_guards: bool,
}

impl Charge {
    fn new(outer_ns: u64, predicted_ms: f64) -> Self {
        Self {
            outer_ns,
            deducted_ns: 0,
            exclusive_ns: outer_ns,
            predicted_ms,
            limit_ms: 2.0 * predicted_ms,
            within_guards: true,
        }
    }

    pub fn within_forecast(self) -> bool {
        self.exclusive_ns as f64 <= self.limit_ms * 1e6
    }

    pub fn within_all_guards(self) -> bool {
        self.within_forecast() && self.within_guards
    }

    pub fn verdict(self) -> &'static str {
        if self.within_all_guards() {
            "pass"
        } else {
            "fail"
        }
    }
}

#[derive(Debug)]
pub struct Report {
    pub by_completion: BTreeMap<u64, Charge>,
    pub wall_ns: u64,
    pub covered_ns: u64,
    /// Additional engine time beyond the union, including concurrent host spans.
    pub concurrent_ns: u64,
    pub unexplained_ns: u64,
}

impl Report {
    /// A lane view or subtotal references the original charges. It adds no new time.
    pub fn subtotal(&self, ids: &[u64]) -> Result<u64, Invalid> {
        let mut used = BTreeSet::new();
        ids.iter().try_fold(0u64, |total, &id| {
            if !used.insert(id) {
                return Err(Invalid::Duplicate(id));
            }
            let charge = self.by_completion.get(&id).ok_or(Invalid::Unknown(id))?;
            total
                .checked_add(charge.exclusive_ns)
                .ok_or(Invalid::Overflow)
        })
    }

    pub fn all_within_limits(&self) -> bool {
        self.by_completion
            .values()
            .all(|charge| charge.within_all_guards())
    }

    pub fn failed_completions(&self) -> Vec<u64> {
        self.by_completion
            .iter()
            .filter_map(|(&id, charge)| (!charge.within_all_guards()).then_some(id))
            .collect()
    }
}

#[derive(Default)]
struct Timeline {
    last_order: Option<usize>,
    open: Vec<(u64, Range<u64>)>,
}

impl Timeline {
    fn enter(
        &mut self,
        order: usize,
        declaration: &Declaration<'_>,
        ns: &Range<u64>,
    ) -> Result<(), Invalid> {
        let id = declaration.key.completion;
        if self
            .last_order
            .replace(order)
            .is_some_and(|prev| order <= prev)
        {
            return Err(Invalid::Order(id));
        }
        while self
            .open
            .last()
            .is_some_and(|(_, outer)| outer.end <= ns.start)
        {
            let _ = self.open.pop();
        }
        if self.open.last().map(|&(parent, _)| parent) != declaration.parent
            || self
                .open
                .last()
                .is_some_and(|(_, outer)| ns.start < outer.start || ns.end > outer.end)
        {
            return Err(Invalid::Interval(id));
        }
        self.open.push((id, ns.clone()));
        Ok(())
    }
}

/// Declarations and observations use entry order per clock, including nested
/// barrier marks. Independent streams may interleave in either sequence.
pub fn account(
    session: Session<'_>,
    wall: Range<u64>,
    plan: &[Declaration<'_>],
    receipts: &[Receipt<'_>],
) -> Result<Report, Invalid> {
    if wall.is_empty() {
        return Err(Invalid::Wall);
    }
    let mut expected = BTreeMap::<u64, (usize, &Declaration)>::new();
    let mut physical = BTreeSet::new();
    for (order, entry) in plan.iter().enumerate() {
        let key = entry.key;
        let id = key.completion;
        if let Some(parent) = entry.parent {
            let (_, outer) = expected.get(&parent).ok_or(Invalid::Order(id))?;
            if key.clock != outer.key.clock || outer.work.is_none() {
                return Err(Invalid::Order(id));
            }
        }
        if expected.insert(id, (order, entry)).is_some()
            || !physical.insert((
                key.clock,
                key.invocation,
                key.node,
                key.part,
                key.occurrence,
            ))
        {
            return Err(Invalid::Duplicate(id));
        }
        if entry.predicted_ms < 0.0
            || !(2e6 * entry.predicted_ms).is_finite()
            || (entry.work.is_none() && entry.predicted_ms != 0.0)
            || !entry
                .guards
                .iter()
                .all(|guard| guard.is_valid(entry.work.is_none()))
        {
            return Err(Invalid::Forecast(id));
        }
    }

    let mut clocks = BTreeMap::<Clock, Timeline>::new();
    let mut by_completion = BTreeMap::<u64, Charge>::new();
    let mut roots = Vec::new();
    let mut total = 0u64;
    for receipt in receipts {
        if receipt.session != session {
            return Err(Invalid::Session);
        }
        let key = receipt.key;
        let id = key.completion;
        if by_completion.contains_key(&id) {
            return Err(Invalid::Duplicate(id));
        }
        let (order, entry) = expected.remove(&id).ok_or(Invalid::Unknown(id))?;
        if key != entry.key {
            return Err(Invalid::Unknown(id));
        }
        if receipt.measurement.as_ref().map(|m| m.work) != entry.work {
            return Err(Invalid::Work(id));
        }
        let Some(mark) = &receipt.measurement else {
            let _ = by_completion.insert(id, Charge::new(0, 0.0));
            continue;
        };
        if mark.work.count == 0
            || mark.work.count > mark.work.capacity
            || mark
                .device_peaks
                .is_some_and(|(live, device)| live > device)
        {
            return Err(Invalid::Work(id));
        }
        let ns = &mark.ns;
        if ns.is_empty() || ns.start < wall.start || ns.end > wall.end {
            return Err(Invalid::Interval(id));
        }
        clocks
            .entry(key.clock)
            .or_default()
            .enter(order, entry, ns)?;
        let elapsed = ns.end - ns.start;
        if let Some(parent) = entry.parent {
            // Deduct the whole child once. Grandchildren reduce only their own parent.
            let outer = by_completion.get_mut(&parent).ok_or(Invalid::Order(id))?;
            outer.exclusive_ns = outer
                .exclusive_ns
                .checked_sub(elapsed)
                .ok_or(Invalid::Interval(id))?;
            outer.deducted_ns = outer.outer_ns - outer.exclusive_ns;
        } else {
            total = total.checked_add(elapsed).ok_or(Invalid::Overflow)?;
            roots.push(ns.clone());
        }
        let _ = by_completion.insert(id, Charge::new(elapsed, entry.predicted_ms));
    }
    if let Some((&missing, _)) = expected.first_key_value() {
        return Err(Invalid::Missing(missing));
    }
    for entry in plan {
        if let Some(charge) = by_completion.get_mut(&entry.key.completion) {
            charge.within_guards = entry
                .guards
                .iter()
                .all(|guard| guard.within_limit(charge.exclusive_ns));
        }
    }

    roots.sort_unstable_by_key(|ns| ns.start);
    let mut end = wall.start;
    let mut gap = 0;
    for root in roots {
        gap += root.start.saturating_sub(end);
        end = end.max(root.end);
    }
    gap += wall.end - end;
    let length = wall.end - wall.start;
    if gap >= length.div_ceil(20) {
        return Err(Invalid::Gap(gap));
    }
    let covered_ns = length - gap;
    Ok(Report {
        by_completion,
        wall_ns: length,
        covered_ns,
        concurrent_ns: total - covered_ns,
        unexplained_ns: gap,
    })
}

#[cfg(test)]
mod tests;
