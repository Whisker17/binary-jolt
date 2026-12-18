use std::sync::Arc;

use binary_jolt_arith::straddle::{Family, WORDS};
use binary_jolt_isa::PortCall;
use binary_jolt_prover::state::ProofScope;
use binary_jolt_verifier::stages::memory::read::ports::RamPortFamily;
use binary_jolt_verifier::stages::memory::read::RamPortPlan;

use super::super::address::address_plan;
#[cfg(test)]
use super::PortBinding;
use super::{
    invalid, Binding, DeviceTable, Layout, PortLease, Prefix, RamPortCounts, ScheduleError,
};

/// Live call counts from the producer, independent of the supplied delta table.
#[derive(Clone, Copy, Debug, Default)]
pub struct CallCounts {
    groups: u32,
    occurrences: u32,
    writers: u32,
}

impl CallCounts {
    /// Supply one count per flavour before padding. Every writing lane needs a
    /// delta slot even when the new word equals the old word.
    pub(crate) fn new(flavours: &[(PortCall, u32)]) -> Result<Self, ScheduleError> {
        let mut counts = Self::default();
        for &(call, live) in flavours {
            counts.groups = counts.groups.checked_add(live).ok_or_else(invalid)?;
            let mut writes = false;
            for port in call.ports() {
                let words = u32::try_from(port.words)
                    .map_err(|_| invalid())?
                    .checked_mul(live)
                    .ok_or_else(invalid)?;
                counts.occurrences = counts.occurrences.checked_add(words).ok_or_else(invalid)?;
                if port.access.writes() {
                    writes = true;
                    counts.writers = counts.writers.checked_add(words).ok_or_else(invalid)?;
                }
            }
            // Joint admission subtracts one writing group per call.
            if !writes {
                return Err(invalid());
            }
        }
        Ok(counts)
    }

    fn complete(self, deltas: Option<&DeviceTable<u64>>) -> bool {
        deltas.map_or(0, DeviceTable::len) == self.writers as usize
    }
}

// A reserved Keccak partition or straddle domain keeps its verifier slot even without a live event.
fn requires_group(family: &RamPortFamily) -> bool {
    family
        .lowering
        .flavours()
        .iter()
        .any(|flavour| flavour.active && matches!(flavour.call, PortCall::Bigint(_)))
}

#[derive(Debug, Default)]
pub(super) struct PortKinds {
    has_calls: bool,
    requires_calls: bool,
    loads: bool,
    stores: bool,
}

impl PortKinds {
    pub(super) fn of(plan: &RamPortPlan) -> Self {
        let mut sources = Self::default();
        for family in plan.families() {
            match family.lowering.straddle_family() {
                None => {
                    sources.has_calls = true;
                    sources.requires_calls |= requires_group(family);
                }
                Some(Family::StraddleLoad) => sources.loads = true,
                Some(Family::StraddleStore) => sources.stores = true,
            }
        }
        sources
    }

    fn accepts(&self, counts: RamPortCounts, source: &ResidentPorts) -> bool {
        let calls = source.calls;
        let Some(stores) = counts.writer_groups.checked_sub(calls.groups as usize) else {
            return false;
        };
        let loads = counts.groups - counts.writer_groups;
        (self.has_calls || calls.groups == 0)
            && (!self.requires_calls || calls.groups != 0)
            && (self.loads || loads == 0)
            && (self.stores || stores == 0)
            && counts.occurrences == calls.occurrences as usize + WORDS * (loads + stores)
            && counts.writers == calls.writers as usize + WORDS * stores
            && calls.complete(source.call_deltas.as_ref())
    }
}

/// Ordered six-u64 records. Straddles use the raw event layout from device_trace.
/// Calls use [cycle | advice_code << 32 | 1 << 63, base0, base1, base2,
/// first_delta, record]. Bases are remapped word indices. Call deltas are in
/// writing port then lane order, including zero increments.
#[derive(Debug, Clone)]
pub struct ResidentPorts {
    pub events: DeviceTable<u64>,
    pub calls: CallCounts,
    pub call_deltas: Option<DeviceTable<u64>>,
    pub prefix: Prefix,
}

#[derive(Clone, Debug)]
pub(crate) struct LiveSource {
    pub(super) source: Arc<ResidentPorts>,
    pub(super) counts: RamPortCounts,
}

impl Layout {
    pub(super) fn check_counts(
        cycles: usize,
        bits: usize,
        plan: &RamPortPlan,
        counts: RamPortCounts,
    ) -> Result<(), ScheduleError> {
        let _ = address_plan(cycles, bits, counts)?;
        let required = plan
            .families()
            .iter()
            .filter(|family| requires_group(family));
        if counts.groups != counts.cycles
            || counts.groups < required.clone().count()
            || counts.writer_groups < required.filter(|f| f.writes).count()
            || counts.families != plan.families().len()
            || counts.writer_families != plan.writers().count()
            || counts.protected != (counts.writer_families != 0)
            || plan.is_empty()
        {
            return Err(invalid());
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn bind(
        &self,
        proof: ProofScope,
        source: ResidentPorts,
    ) -> Result<PortBinding<'_>, ScheduleError> {
        self.set_source(proof, source, self.counts)?;
        Ok(PortBinding(self))
    }

    pub(crate) fn bind_live(
        &self,
        proof: ProofScope,
        source: ResidentPorts,
        counts: RamPortCounts,
    ) -> Result<PortLease, ScheduleError> {
        self.set_source(proof, source, counts)?;
        Ok(PortLease(Arc::clone(&self.state)))
    }

    fn set_source(
        &self,
        proof: ProofScope,
        source: ResidentPorts,
        counts: RamPortCounts,
    ) -> Result<(), ScheduleError> {
        Self::check_counts(1 << self.log_t, self.bits, &self.plan, counts)?;
        let mut slot = self.state.lock().map_err(|_| invalid())?;
        if slot.is_some()
            || !self.counts.covers(counts)
            || source.events.len() != 6 * counts.cycles
            || source.prefix.fields().len() > self.prefix_capacity
        {
            return Err(invalid());
        }
        let live = LiveSource {
            source: Arc::new(source),
            counts,
        };
        *slot = Some((proof, Binding::Source(live)));
        Ok(())
    }

    pub(crate) fn source(&self, proof: ProofScope) -> Result<Option<LiveSource>, ScheduleError> {
        let slot = self.state.lock().map_err(|_| invalid())?;
        Ok(match slot.as_ref() {
            Some((scope, Binding::Source(live)))
                if *scope == proof && self.kinds.accepts(live.counts, &live.source) =>
            {
                Some(live.clone())
            }
            _ => None,
        })
    }
}
