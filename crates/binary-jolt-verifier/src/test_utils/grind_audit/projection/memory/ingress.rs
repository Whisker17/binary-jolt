use std::error::Error;

use super::{EventSite, PricedEvent};
use crate::claims::bytecode_read::FamilyOccupancy;
use crate::continuation::Role;
use crate::error::ProofDecodeError;
use crate::grinding::{GroupKind, PhaseSite, PhaseTable, RoundBatch};
use crate::stages::memory::bytecode::MemoryBytecodeBatchSumchecks;
use crate::statement::FamilyDescriptor;
use crate::test_utils::grind_audit::{BinaryPhase, Phase, LANE_RATE_BYTES, WORD_BYTES};
use crate::test_utils::transcript_inventory::DuplexEventInventory;
use crate::transcript::recorded_fixture;
use binary_jolt_arith::Layout;
use jolt_field::{CanonicalBytes, Zero, F128};
use jolt_verifier::stages::relations::ConcreteSumcheck;

pub(in crate::test_utils::grind_audit) struct MemoryIngress(Vec<PricedEvent>);

impl MemoryIngress {
    pub(in crate::test_utils::grind_audit) fn new(
        table: &PhaseTable,
        batch: RoundBatch,
        native: Option<PricedEvent>,
    ) -> Result<Self, ProofDecodeError> {
        let entries = table
            .prefix_before(batch)
            .ok_or(ProofDecodeError::ProofShape)?;
        let mut native_open = native.is_some();
        let mut run = native.into_iter().collect::<Vec<_>>();
        let mut protect = false;
        for entry in entries {
            let Some((site, groups, _)) = entry.physical_phase() else {
                continue;
            };
            if site == Some(PhaseSite::Ports) {
                break;
            }
            if groups
                .iter()
                .all(|group| matches!(group.kind, GroupKind::ColumnPoint { .. }))
            {
                continue;
            }
            let mut event = PricedEvent::from_entry(entry).ok_or(ProofDecodeError::ProofShape)?;
            if site == Some(PhaseSite::RamProtect) {
                protect = true;
            }
            if at(&event, PhaseSite::KeccakRecords) {
                event.inventory.absorbed_blocks += 1;
            }
            if let Some(previous) = run.last_mut() {
                if native_open && join(previous, &event) {
                    native_open = false;
                    continue;
                }
            }
            native_open = false;
            run.push(event);
        }
        if batch == RoundBatch::Read && !protect {
            run.push(native_protection());
        }
        Ok(Self(run))
    }

    pub(super) fn events(&self) -> &[PricedEvent] {
        &self.0
    }

    pub(in crate::test_utils::grind_audit) fn with_endpoint_fields(
        mut self,
        fields: usize,
    ) -> Result<Self, ProofDecodeError> {
        let end = self.0.last_mut().ok_or(ProofDecodeError::ProofShape)?;
        end.inventory.absorbed_blocks += fields;
        Ok(self)
    }

    pub(in crate::test_utils::grind_audit) fn into_events(self) -> Vec<PricedEvent> {
        self.0
    }

    pub(super) fn check_read(&self, phases: &[Phase]) -> Result<(), Box<dyn Error>> {
        let read = |phase: &Phase| matches!(phase.name, "Output" | "RegisterRead" | "RamProtect");
        let mut recorded = phases
            .iter()
            .skip_while(|phase| !matches!(phase.name, "Output" | "RegisterRead"))
            .take_while(|phase| read(phase));
        for event in &self.0 {
            let phase = recorded.next().ok_or("missing recorded Read ingress")?;
            if !event.matches_recorded(phase) {
                return Err(
                    format!("Read ingress differs at {:?} ({})", event.site, phase.name).into(),
                );
            }
        }
        if recorded.next().is_some() {
            return Err("unprojected Read ingress".into());
        }
        Ok(())
    }
}

fn at(event: &PricedEvent, site: PhaseSite) -> bool {
    event.site == EventSite::Phase(Some(site)) || event.tail == Some(site)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::test_utils::grind_audit) struct AddressOccupancy {
    families: FamilyOccupancy,
    straddle: bool,
}

impl AddressOccupancy {
    pub(super) fn with_advice(mut self) -> Self {
        self.families.advice = true;
        self
    }

    pub(super) fn with_bigint(mut self) -> Self {
        self.families.bigint = true;
        self
    }

    pub(super) fn of(descriptor: &FamilyDescriptor, pair: bool) -> Self {
        Self {
            families: FamilyOccupancy {
                advice: descriptor.has_integer_records() || !descriptor.binary().is_empty(),
                bigint: descriptor.has_bigint_records(),
                pair,
            },
            straddle: descriptor
                .straddle_records()
                .into_iter()
                .any(|records| records.is_some()),
        }
    }

    pub(crate) fn for_native(advice: bool, straddle: bool) -> Self {
        Self::for_retained(advice, false, straddle)
    }

    pub(super) fn for_retained(advice: bool, pair: bool, straddle: bool) -> Self {
        Self {
            families: FamilyOccupancy {
                advice,
                bigint: false,
                pair,
            },
            straddle,
        }
    }

    pub(crate) fn coefficients(
        self,
        trace: usize,
        layout: &Layout,
        role: Role,
        committed: bool,
    ) -> Result<(BinaryPhase, usize), ProofDecodeError> {
        let mut transcript = recorded_fixture(b"memory-geometry");
        let bytecode = MemoryBytecodeBatchSumchecks::<F128>::for_geometry(trace, layout)
            .map_err(|_| ProofDecodeError::ProofShape)?;
        let mut address = bytecode.bytecode_read_address.with_occupancy(self.families);
        if self.straddle {
            address = address.with_straddle(F128::zero());
        }
        if committed && !role.has_output() {
            address = address.with_halt_check(false);
        }
        let _ = address
            .draw_challenges(&mut transcript)
            .map_err(|_| ProofDecodeError::ProofShape)?;
        let inventory = DuplexEventInventory::from_events(transcript.events())
            .map_err(|_| ProofDecodeError::ProofShape)?;
        if inventory.phases.len() != 1 || inventory.raw_squeeze_calls != 0 {
            return Err(ProofDecodeError::ProofShape);
        }
        Ok((
            BinaryPhase::scheduled(1, 0, inventory.field_draws, inventory.absorb_blocks),
            inventory.field_draws,
        ))
    }
}

fn native_protection() -> PricedEvent {
    PricedEvent::binary(
        EventSite::Phase(Some(PhaseSite::RamProtect)),
        BinaryPhase::scheduled(1, 0, 1, 0),
        1,
        1,
    )
}

fn join(first: &mut PricedEvent, second: &PricedEvent) -> bool {
    let (Some(price), Some(after)) = (&mut first.price, &second.price) else {
        return false;
    };
    if after.checked_bits != 0 {
        return false;
    }
    price.loss = price.loss.max(after.loss);
    first.coordinates += second.coordinates;
    if let EventSite::Phase(Some(site)) = second.site {
        first.tail = Some(site);
    }
    let squeezed = (first.coordinates * F128::NUM_BYTES
        + usize::from(price.checked_bits != 0) * WORD_BYTES)
        .div_ceil(LANE_RATE_BYTES);
    first.inventory.absorbed_blocks += second.inventory.absorbed_blocks;
    first.inventory.squeezed_blocks = squeezed;
    first.inventory.max_phase_blocks = squeezed;
    true
}
