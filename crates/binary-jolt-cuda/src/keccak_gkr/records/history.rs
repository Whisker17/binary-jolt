//! K retains the prepared Z receipt and the two ranked sources through regeneration.
use std::rc::Rc;

use binary_jolt_isa::PortCall;

use super::{Identity, KeccakGkrError, Plan, Source, BAD};
pub use crate::device::schedule::ram::ports::history::HistoryIdentity;
use crate::device::schedule::ram::ports::{
    history::{KeccakHistory, KeccakPartition, KeccakPartitionExt},
    indexed::replay::{ReplayOrder, ReplayTargets, Replayed},
};
use crate::device::DeviceTable;

#[derive(Clone)]
pub struct History {
    pub(super) identity: Identity,
    pub(super) source: [Source; 2],
    pub(super) counts: [u32; 2],
    pub(super) counters: [[u16; 2]; 2],
    capacity: [u32; 2],
    pub(super) lowest: u64,
    pub(super) trace_bits: u32,
    pub(super) ram_bits: u32,
    pub(super) fault: u64,
    pub(super) completion: u64,
    pub(super) invocation: u64,
    leases: Option<Rc<Leases>>,
}

struct Leases {
    expected: HistoryIdentity,
    bits: [u32; 2],
    invocation: DeviceTable<u64>,
    failure: DeviceTable<u32>,
    _completion: DeviceTable<u64>,
    _families: [Option<KeccakHistory>; 2],
}

/// Retain opaque claims before scatter consumes the targets. Only the
/// matching prepared replay can open the ordered tables.
pub struct ReplayHandoff {
    order: ReplayOrder,
    expected: HistoryIdentity,
    token: u64,
    bits: [u32; 2],
    pub(super) counters: [[u16; 2]; 2],
    counts: [usize; 2],
}

impl Plan {
    pub fn with_history(mut self, expected: HistoryIdentity) -> Result<Self, KeccakGkrError> {
        expected.check().map_err(|_| BAD)?;
        if self.expected_history.is_some()
            || self.identity.statement != expected.statement
            || self.identity.generation != expected.generation
            || self.identity.cut != expected.cut
            || self.identity.suite != u64::from(expected.suite.id())
            || self.layout.lowest_address() != expected.lowest_address
            || self.layout.log_K_ram() != expected.address_bits as usize
        {
            return Err(BAD);
        }
        self.expected_history = Some(expected);
        Ok(self)
    }

    pub fn reserve_replay(
        &self,
        targets: &ReplayTargets<'_>,
    ) -> Result<ReplayHandoff, KeccakGkrError> {
        let mut ticket = ReplayHandoff {
            order: targets.ordering(),
            expected: targets.identity(),
            token: targets.invocation(),
            bits: [0; 2],
            counters: [[0; 2]; 2],
            counts: [0; 2],
        };
        let plan = targets.plan();
        for (part, bits, pop, slot) in plan.keccak_rules() {
            let p = part.index();
            let call = plan.call(pop.family, pop.flag).map_err(|_| BAD)?;
            if part.flavours().get(pop.flag).copied().map(PortCall::Keccak) != Some(call)
                || ticket.counters[p][pop.flag] != 0
                || bits == 0
                || (ticket.bits[p] != 0 && ticket.bits[p] != bits)
            {
                return Err(BAD);
            }
            ticket.bits[p] = bits;
            ticket.counters[p][pop.flag] = slot;
            ticket.counts[p] += pop.live;
        }
        ticket.check(self)?;
        Ok(ticket)
    }
}

impl ReplayHandoff {
    pub fn counts(&self) -> [usize; 2] {
        self.counts
    }

    fn check(&self, plan: &Plan) -> Result<(), KeccakGkrError> {
        if plan.expected_history != Some(self.expected)
            || self.token != plan.identity.history_token
            || self.bits != plan.bits
            || self
                .counts
                .into_iter()
                .zip(plan.live)
                .any(|(n, cap)| n > cap as usize)
        {
            return Err(BAD);
        }
        Ok(())
    }

    /// Z checks the receipt claims before lending the tables. Its device
    /// completion stamp and failure latch are checked again before projection.
    pub fn bind(
        self,
        replayed: &Replayed,
        plan: &Plan,
        invocation: &DeviceTable<u64>,
    ) -> Result<History, KeccakGkrError> {
        let indexed = replayed.history();
        if indexed.invocation() != self.token || indexed.identity() != self.expected {
            return Err(KeccakGkrError::Order("stale Keccak reservation"));
        }
        self.check(plan)?;
        let completion = self.order.completion(replayed).map_err(|_| BAD)?;
        let failure = indexed.failure();
        if invocation.len() != 6
            || !failure.ctx.same_context(&invocation.ctx)
            || !failure.ctx.same_context(&completion.ctx)
            || !failure.is_read_only()
            || !completion.is_read_only()
            || completion.len() != 4
        {
            return Err(BAD);
        }
        let mut source = [Source::default(); 2];
        let families = KeccakPartition::ALL.map(|part| replayed.keccak(part).cloned());
        for part in KeccakPartition::ALL {
            let p = part.index();
            let n = self.counts[p];
            let Some(k) = &families[p] else {
                if n != 0 {
                    return Err(BAD);
                }
                continue;
            };
            let (headers, payload) = k.tables(self.expected).map_err(|_| BAD)?;
            if n == 0
                || headers.len() != 4 * n
                || payload.len() != part.stride() * n
                || k.invocation() != self.token
                || !k.completion().lease.same_claim(&completion.lease)
                || !k.failure().lease.same_claim(&failure.lease)
                || !headers.is_read_only()
                || !payload.is_read_only()
                || !failure.ctx.same_context(&headers.ctx)
                || !failure.ctx.same_context(&payload.ctx)
            {
                return Err(BAD);
            }
            source[p] = Source {
                ranked: headers.device().addr() as u64,
                history: payload.device().addr() as u64,
            };
        }
        Ok(History {
            source,
            counts: self.counts.map(|n| n as u32),
            counters: self.counters,
            identity: plan.identity,
            capacity: plan.live,
            lowest: self.expected.lowest_address,
            trace_bits: self.expected.log_t,
            ram_bits: self.expected.address_bits,
            completion: completion.device().addr() as u64,
            fault: failure.device().addr() as u64,
            invocation: invocation.device().addr() as u64,
            leases: Some(Rc::new(Leases {
                expected: self.expected,
                bits: self.bits,
                invocation: invocation.clone(),
                failure: failure.clone(),
                _completion: completion.clone(),
                _families: families,
            })),
        })
    }
}

impl History {
    pub(super) fn validate(&self, plan: &Plan) -> Result<(), KeccakGkrError> {
        if self.identity != plan.identity
            || self.capacity != plan.live
            || self
                .counts
                .into_iter()
                .zip(plan.live)
                .any(|(n, cap)| n > cap)
            || !(1..=26).contains(&self.trace_bits)
            || !(1..=25).contains(&self.ram_bits)
            || u64::from(self.counts[0]) + u64::from(self.counts[1]) > 1u64 << self.trace_bits
        {
            return Err(BAD);
        }
        match self.leases.as_deref() {
            Some(l)
                if plan.placement.is_some()
                    && Some(l.expected) == plan.expected_history
                    && l.bits == plan.bits =>
            {
                Ok(())
            }
            #[cfg(test)]
            None => Ok(()),
            _ => Err(BAD),
        }
    }

    pub(super) fn check_stream(&self, stream: u64) -> Result<(), KeccakGkrError> {
        match self.leases.as_deref() {
            Some(l) if stream == l.invocation.ctx.device().compute.addr() as u64 => Ok(()),
            #[cfg(test)]
            None => Ok(()),
            _ => Err(BAD),
        }
    }

    pub(super) fn fault_bytes(&self) -> usize {
        self.leases.as_ref().map_or(3, |l| l.failure.len()) * size_of::<u32>()
    }
}

#[cfg(all(test, feature = "test-utils"))]
mod tests;
