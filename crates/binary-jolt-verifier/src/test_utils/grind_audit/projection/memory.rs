mod check;
pub(crate) use check::check_memory_projection;
mod frontier;
pub use frontier::{MemoryEnvelope, MemoryFrontier};
mod hull;
pub use hull::{read_ceiling, BytecodeHull};
pub(in crate::test_utils::grind_audit) mod ingress;
pub(super) mod placement;
mod retained;

pub(in crate::test_utils::grind_audit) use retained::project_ports;
pub use retained::RetainedMemory;

use std::{collections::BTreeMap, error::Error};

use binary_jolt_arith::{family::pointer::Pointer, Layout};

use super::{
    fold_domain, DomainSlice, EventInventory, EventSite, PricedEvent, ProjectionSink,
    ProjectionStats, StateId,
};
use crate::admission::descriptor::RegistrationDescriptor;
use crate::bitz::bigint::pointer::BigintPointer;
use crate::bitz::bigint::BigintClassPlacement;
use crate::bitz::bridge::{
    bigint_record::BigintRecordReduction, certificate::PointerCertificate, records::RecordRelation,
};
use crate::commitment::BitsCommitmentScheme;
use crate::continuation::Role;
use crate::error::{BinaryJoltVerifierError, ProofDecodeError};
use crate::grinding::{phase, phase_bits, PhaseSite, PhaseTable, RoundBatch};
use crate::hosting::Hosting;
use crate::program::ProgramShape;
use crate::proof::{BytecodeAddressValues, LinkPresence};
use crate::stages::hosted::HostSchedule;
use crate::stages::link::binary::{shapes, BinaryRecordShape};
use crate::stages::memory::bytecode::MemoryBytecodeBatchSumchecks;
use crate::stages::memory::read::RamPortFields;
use crate::stages::reduce::ports::{PortContribution, PortSchedule};
use crate::statement::{CheckedInputs, FamilyDescriptor};
use crate::test_utils::grind_audit::{BinaryPhase, Phase};
use ingress::{AddressOccupancy, MemoryIngress};
use jolt_field::F128;
use jolt_sumcheck::BatchPrelude;
use placement::PlacementCeiling;

pub struct MemoryClass {
    ordinal: usize,
    live: u64,
    height: usize,
    degrees: Vec<usize>,
    fields: usize,
    port: Option<PortContribution>,
    exponents: Vec<u32>,
}

impl MemoryClass {
    pub(super) fn placed(class: &BigintClassPlacement) -> Result<Self, ProofDecodeError> {
        let degrees = BigintRecordReduction::planned_degrees(class)
            .map_err(|_| ProofDecodeError::ProofShape)?;
        Ok(Self {
            ordinal: class.ordinal(),
            live: class.live(),
            height: degrees.len(),
            degrees,
            fields: BigintRecordReduction::planned_claim_count(class),
            port: None,
            exponents: Vec::new(),
        })
    }

    /// Compiles the class options for one fixed layout and port mode. The
    /// domain supplies the live-count guard. The placement guard uses each
    /// option's tile exponents on these same widths.
    pub fn for_domain(
        descriptor: &FamilyDescriptor,
        domain: &DomainSlice,
        port_fields: Option<RamPortFields>,
    ) -> Result<Vec<Self>, BinaryJoltVerifierError> {
        let trace = u32::try_from(descriptor.log_T()).map_err(|_| ProofDecodeError::ProofShape)?;
        let pointer = BigintPointer::geometry(trace).map_err(|_| ProofDecodeError::ProofShape)?;
        let mut classes = Vec::new();
        for (ordinal, axis) in domain.axes.iter().enumerate() {
            for choice in axis {
                let Some(height) = choice.height else {
                    continue;
                };
                let live = choice.cycles;
                if live > domain.available_cycles {
                    continue;
                }
                let (mut exponents, port) =
                    descriptor.project_bigint_class(&pointer, ordinal, live, port_fields)?;
                exponents.sort_unstable();
                classes.push(Self {
                    ordinal,
                    live,
                    height,
                    degrees: BigintRecordReduction::degrees_for(live, &pointer)?,
                    fields: BigintRecordReduction::claim_count_for(&pointer),
                    port,
                    exponents,
                });
            }
        }
        Ok(classes)
    }
}

/// Fixes the other families and native Bytecode geometry. All class
/// options in the same fold must share its admitted placement and port mode.
pub struct MemoryProjection {
    widths: Vec<usize>,
    ingress: MemoryIngress,
    bigint_ingress: Option<MemoryIngress>,
    integer_ingress: [Option<MemoryIngress>; 2],
    members: usize,
    fields: usize,
    parameters: PortParameters,
    ceiling: Option<PlacementCeiling>,
}

struct NativeMemory {
    occupancy: AddressOccupancy,
    coefficients: PricedEvent,
    bigint_coefficients: Option<PricedEvent>,
    integer_coefficients: [Option<PricedEvent>; 2],
    endpoint_fields: usize,
    prelude: BatchPrelude<F128>,
}

impl NativeMemory {
    fn new(
        trace: usize,
        layout: &Layout,
        role: Role,
        occupancy: AddressOccupancy,
        committed: bool,
    ) -> Result<Self, ProofDecodeError> {
        let prelude = MemoryBytecodeBatchSumchecks::<F128>::geometry_for(trace, layout)
            .map_err(|_| ProofDecodeError::ProofShape)?;
        let coefficients = |occupancy: AddressOccupancy| {
            let (phase, draws) = occupancy.coefficients(trace, layout, role, committed)?;
            Ok::<_, ProofDecodeError>(PricedEvent::binary(EventSite::Phase(None), phase, draws, 1))
        };
        let bigint = occupancy.with_bigint();
        let advice = occupancy.with_advice();
        let integer_coefficients = if layout.configuration().m() && advice != occupancy {
            [
                Some(coefficients(advice)?),
                layout
                    .configuration()
                    .xbigint()
                    .then(|| coefficients(advice.with_bigint()))
                    .transpose()?,
            ]
        } else {
            [None, None]
        };
        Ok(Self {
            occupancy,
            coefficients: coefficients(occupancy)?,
            bigint_coefficients: (layout.configuration().xbigint() && bigint != occupancy)
                .then(|| coefficients(bigint))
                .transpose()?,
            integer_coefficients,
            endpoint_fields: BytecodeAddressValues::elements(committed),
            prelude,
        })
    }
}

/// Reuses native geometry across fixed family placements of the same trace and role.
pub struct FixedMemory {
    trace: usize,
    role: Role,
    committed: bool,
    native: BTreeMap<(u16, usize), Vec<NativeMemory>>,
}

impl FixedMemory {
    pub fn new(trace: usize, role: Role, committed: bool) -> Self {
        Self {
            trace,
            role,
            committed,
            native: BTreeMap::new(),
        }
    }

    /// Visits a retained-family placement with no Xbigint classes to fold.
    pub fn visit(
        &mut self,
        descriptor: &FamilyDescriptor,
        [read, bytecode]: &mut [Vec<PricedEvent>; 2],
    ) -> Result<(), BinaryJoltVerifierError> {
        let host = self.retained(descriptor, read)?;
        Ok(host.visit(Front::default(), &host.widths, bytecode)?)
    }

    /// Projects Read ingress and the Bytecode host on a placed native prefix.
    pub fn retained(
        &mut self,
        descriptor: &FamilyDescriptor,
        read: &mut Vec<PricedEvent>,
    ) -> Result<MemoryProjection, BinaryJoltVerifierError> {
        if descriptor.has_bigint_records() || descriptor.log_T() != self.trace {
            return Err(ProofDecodeError::ProofShape.into());
        }
        let layout = descriptor.layout();
        let pair = LinkPresence::of_families(descriptor).gf;
        let occupancy = AddressOccupancy::of(descriptor, pair);
        let role = self.role;
        let native = self.native(layout, occupancy)?;
        let (plan, _, ports) = descriptor.staged_ports()?;
        let fields = plan.fields(ports.protected());
        let (host, table) =
            MemoryProjection::with_native(descriptor, role, ports.schedule(), native)?;
        MemoryProjection::read_ingress(&table, fields, read)?;
        Ok(host)
    }

    fn native(
        &mut self,
        layout: &Layout,
        occupancy: AddressOccupancy,
    ) -> Result<&NativeMemory, ProofDecodeError> {
        let candidates = self
            .native
            .entry((layout.configuration().mask(), layout.log_K_bytecode()))
            .or_default();
        if let Some(index) = candidates.iter().position(|g| g.occupancy == occupancy) {
            candidates.get(index).ok_or(ProofDecodeError::ProofShape)
        } else {
            candidates.push(NativeMemory::new(
                self.trace,
                layout,
                self.role,
                occupancy,
                self.committed,
            )?);
            candidates.last().ok_or(ProofDecodeError::ProofShape)
        }
    }
}

impl MemoryProjection {
    pub fn bytecode_framing(
        &self,
        pointer: &Pointer,
        framing: &mut [Vec<PricedEvent>; 2],
    ) -> Result<&[usize], ProofDecodeError> {
        for (run, record) in framing.iter_mut().zip([None, Some(pointer)]) {
            let front = Front::default();
            self.start_run(front, record.is_some(), run)?;
            self.endpoints(
                front,
                record.map_or(0, PointerCertificate::reads_for_pointer),
                run,
            );
        }
        Ok(&self.widths)
    }

    pub fn for_placement(
        descriptor: &FamilyDescriptor,
        role: Role,
        ports: &PortSchedule,
        committed: bool,
    ) -> Result<Self, ProofDecodeError> {
        let pair = LinkPresence::of_families(descriptor).gf;
        let occupancy = AddressOccupancy::of(descriptor, pair);
        let native = NativeMemory::new(
            descriptor.log_T(),
            descriptor.layout(),
            role,
            occupancy,
            committed,
        )?;
        let (projection, _) = Self::with_native(descriptor, role, ports, &native)?;
        Ok(projection)
    }

    fn with_native(
        descriptor: &FamilyDescriptor,
        role: Role,
        ports: &PortSchedule,
        native: &NativeMemory,
    ) -> Result<(Self, PhaseTable), ProofDecodeError> {
        let hosting = Hosting::before_bigint_records(descriptor)?.with_port_schedule(ports);
        let keccak_fields = descriptor
            .keccak_ports()
            .iter()
            .map(|table| table.shape.link_outputs().len())
            .sum::<usize>();
        let binary_fields = shapes(descriptor)
            .map_err(|_| ProofDecodeError::ProofShape)?
            .iter()
            .map(BinaryRecordShape::record_outputs)
            .sum::<usize>();
        let integer_fields = descriptor
            .integer_placement()
            .map_or(0, PointerCertificate::planned_read_count);
        Self::with_hosting(
            &hosting,
            descriptor.layout(),
            role,
            ports,
            native,
            keccak_fields + binary_fields + integer_fields,
        )
    }

    fn read_ingress(
        table: &PhaseTable,
        fields: RamPortFields,
        read: &mut Vec<PricedEvent>,
    ) -> Result<(), ProofDecodeError> {
        let ingress = MemoryIngress::new(table, RoundBatch::Read, None)?
            .with_endpoint_fields(fields.read() + fields.value())?;
        read.clear();
        read.extend_from_slice(ingress.events());
        Ok(())
    }

    fn with_hosting(
        hosting: &Hosting,
        layout: &Layout,
        role: Role,
        ports: &PortSchedule,
        native: &NativeMemory,
        record_fields: usize,
    ) -> Result<(Self, PhaseTable), ProofDecodeError> {
        let table = PhaseTable::memory_ingress(layout, role, hosting)?;
        let groups = hosting.port_groups(PhaseSite::Ports);
        let batch = RoundBatch::Bytecode;
        let projection = Self {
            widths: hosting.widths(batch, &native.prelude)?,
            ingress: MemoryIngress::new(&table, batch, Some(native.coefficients.clone()))?,
            bigint_ingress: native
                .bigint_coefficients
                .as_ref()
                .map(|event| MemoryIngress::new(&table, batch, Some(event.clone())))
                .transpose()?,
            integer_ingress: {
                let build = |event: &Option<PricedEvent>| {
                    event
                        .as_ref()
                        .map(|event| MemoryIngress::new(&table, batch, Some(event.clone())))
                        .transpose()
                };
                let [plain, bigint] = &native.integer_coefficients;
                [build(plain)?, build(bigint)?]
            },
            members: native.prelude.members.len() + hosting.members(batch).count(),
            fields: native.endpoint_fields + record_fields + ports.fields.iter().sum::<usize>(),
            parameters: PortParameters {
                coordinates: phase::elements(&groups),
                loss: phase::loss(&groups),
            },
            ceiling: None,
        };
        Ok((projection, table))
    }

    /// Enforces the fixed-layout row ceiling and total tile cap for empty M.
    pub fn with_fixed_layout_ceiling(
        mut self,
        descriptor: &FamilyDescriptor,
        row: &RegistrationDescriptor,
    ) -> Result<Self, BinaryJoltVerifierError> {
        self.ceiling = Some(PlacementCeiling::new(descriptor, row)?);
        Ok(self)
    }

    fn ingress(&self, front: Front, integer: bool) -> &[PricedEvent] {
        if integer {
            let [plain, bigint] = &self.integer_ingress;
            if let Some(ingress) = if front.bigint { bigint } else { plain } {
                return ingress.events();
            }
        }
        if front.bigint {
            self.bigint_ingress.as_ref().unwrap_or(&self.ingress)
        } else {
            &self.ingress
        }
        .events()
    }

    fn port_parameters(&self, front: Front) -> Result<Option<BinaryPhase>, ProofDecodeError> {
        let coordinates = self.parameters.coordinates + front.parameters.coordinates;
        if coordinates == 0 {
            return Ok(None);
        }
        let loss = self.parameters.loss.max(front.parameters.loss);
        let bits = phase_bits(loss)?.map_or(0, |bits| u32::from(bits.get()));
        Ok(Some(BinaryPhase::scheduled(loss, bits, coordinates, 0)))
    }

    fn mixing(&self, front: Front, integer: bool) -> (BinaryPhase, usize) {
        BinaryPhase::bytecode_mixing(self.members, front.members, integer)
    }

    fn endpoints(&self, front: Front, extra: usize, run: &mut Vec<PricedEvent>) {
        run.push(PricedEvent::binary(
            EventSite::Phase(None),
            BinaryPhase::bytecode_endpoints(self.fields, front.fields, extra),
            0,
            1,
        ));
    }

    fn visit(
        &self,
        front: Front,
        widths: &[usize],
        run: &mut Vec<PricedEvent>,
    ) -> Result<(), ProofDecodeError> {
        self.visit_run(front, None, widths, run)
    }

    fn visit_run(
        &self,
        front: Front,
        integer: Option<IntegerRecord>,
        widths: &[usize],
        run: &mut Vec<PricedEvent>,
    ) -> Result<(), ProofDecodeError> {
        self.start_run(front, integer.is_some(), run)?;
        PhaseTable::visit_runs(RoundBatch::Bytecode, widths.iter().copied(), |entry| {
            run.extend(PricedEvent::from_entry(&entry));
        })?;
        self.endpoints(front, integer.map_or(0, |record| record.fields), run);
        Ok(())
    }

    fn start_run(
        &self,
        front: Front,
        occupied: bool,
        run: &mut Vec<PricedEvent>,
    ) -> Result<(), ProofDecodeError> {
        run.clear();
        run.extend_from_slice(self.ingress(front, occupied));
        if let Some(phase) = self.port_parameters(front)? {
            run.push(PricedEvent::binary(
                EventSite::Phase(Some(PhaseSite::Ports)),
                phase,
                self.parameters.coordinates + front.parameters.coordinates,
                1,
            ));
        }
        let (mixing, coefficients) = self.mixing(front, occupied);
        run.push(PricedEvent::binary(
            EventSite::Phase(None),
            mixing,
            coefficients,
            1,
        ));
        Ok(())
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
struct PortParameters {
    coordinates: usize,
    loss: u64,
}

#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
struct Front {
    executed: usize,
    bigint: bool,
    members: usize,
    fields: usize,
    parameters: PortParameters,
}

#[derive(Clone, Copy, Default)]
struct IntegerRecord {
    rounds: usize,
    degree: usize,
    fields: usize,
}

impl IntegerRecord {
    fn width_effect(self, native: &[usize]) -> Option<(usize, usize)> {
        // The unchanged high-aligned rounds don't distinguish two placements
        // with the same degree and the same outermost changed round.
        let rounds = if self.rounds > native.len() {
            self.rounds
        } else {
            native
                .iter()
                .rev()
                .take(self.rounds)
                .rposition(|&degree| degree < self.degree)?
                + 1
        };
        Some((rounds, self.degree))
    }
}

#[cfg(test)]
mod tests;
