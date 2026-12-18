//! Ordinary cuts pay only for increases in the rounded per-domain capacities.
//! A run profile instead fixes the entire charge when the profile is installed.

use super::{ChunkCensus, RecordBudget};
use crate::continuation::capacity::CapacityRule;
use binary_jolt_arith::family::capacity::RecordType;
use binary_jolt_arith::TraceExponent;

#[derive(Clone)]
pub(super) struct Reservation {
    capacities: [u32; RecordType::COUNT],
    charged: u64,
    cycles: u64,
}

impl Reservation {
    pub(super) fn new(log_t: TraceExponent) -> Self {
        Self {
            capacities: [0; RecordType::COUNT],
            charged: 0,
            cycles: log_t.cycles() as u64,
        }
    }

    pub(super) fn capacity(&self, d: usize) -> u64 {
        self.capacities.get(d).copied().map_or(0, u64::from)
    }

    pub(super) fn growth(&self, d: usize, count: u64, limit: u64) -> Option<u64> {
        let current = self.capacity(d);
        if count <= current {
            return Some(0);
        }
        let next = rounded(count)?;
        (next <= limit && next - current <= self.cycles - self.charged).then_some(next - current)
    }

    #[expect(
        clippy::expect_used,
        reason = "growth already checked rounding and the trace limit before the counters advance"
    )]
    pub(super) fn commit(&mut self, d: usize, count: u64) {
        let current = self.capacity(d);
        if count > current {
            let next = rounded(count).expect("accepted record count fits the trace");
            self.charged += next - current;
            self.capacities[d] = next as u32;
        }
    }

    pub(super) fn remaining(&self) -> u64 {
        self.cycles - self.charged
    }

    pub(super) fn reset(&mut self) {
        self.charged = 0;
        self.capacities.fill(0);
    }
}

pub(super) fn rounded(count: u64) -> Option<u64> {
    CapacityRule::default()
        .round(u32::try_from(count).ok()?)
        .ok()
        .map(u64::from)
}

impl RecordBudget {
    pub(in crate::continuation) fn with_ladder(mut self, log_t: TraceExponent) -> Self {
        self.reservation = Some(Reservation::new(log_t));
        self
    }
}

impl ChunkCensus {
    pub(in crate::continuation) fn covers(&self, live: &Self) -> bool {
        let fits = |(capacity, count): (&u64, &u64)| count <= capacity;
        self.m.iter().zip(&live.m).all(fits)
            && self.bigint.iter().zip(&live.bigint).all(fits)
            && self.straddles.iter().zip(&live.straddles).all(fits)
            && self
                .calls
                .gf
                .iter()
                .chain(&self.calls.carryless)
                .chain(&self.calls.keccak)
                .zip(
                    live.calls
                        .gf
                        .iter()
                        .chain(&live.calls.carryless)
                        .chain(&live.calls.keccak),
                )
                .all(|(cap, count)| count <= cap)
    }
}
