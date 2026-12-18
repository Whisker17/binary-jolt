use std::{collections::BTreeSet, error::Error};

use binary_jolt_arith::{straddle::Family, FamilyKind, Layout};

use super::{
    AddressOccupancy, BinaryPhase, BinaryRecordShape, EventSite, FixedMemory, Front, MemoryClass,
    MemoryIngress, MemoryProjection, PortParameters, PricedEvent, RecordRelation, RetainedMemory,
};
use crate::bitz::{bridge::certificate::PointerCertificate, plan::BIGINT_CLASSES};
use crate::continuation::Role;
use crate::error::ProofDecodeError;
use crate::grinding::{phase, PhaseSite, PhaseTable, RoundBatch};
use crate::hosting::Hosting;
use crate::stages::link::binary::descriptor::PointerLayout;
use crate::stages::memory::read::verify::RamProtection;
use crate::stages::reduce::ports::PortSchedule;
use crate::test_utils::grind_audit::{m_pointer_ceiling, projected_port_plan};

/// The maximum at a High-aligned round is one of its contributing degrees.
/// Keep the alternatives, since the worst price need not have the largest degree.
#[derive(Default, Clone)]
pub struct BytecodeHull {
    pub degrees: Vec<BTreeSet<usize>>,
    front: Front,
    records: Vec<BinaryPhase>,
    product_prices: Vec<BinaryPhase>,
}

pub type Framing<'a> = (
    Vec<BinaryPhase>,
    &'a [BinaryPhase],
    Option<BinaryPhase>,
    BinaryPhase,
    Vec<usize>,
);

impl BytecodeHull {
    fn include(&mut self, widths: &[usize]) {
        if self.degrees.len() < widths.len() {
            self.degrees.resize_with(widths.len(), BTreeSet::new);
        }
        for (set, &degree) in self.degrees.iter_mut().zip(widths.iter().rev()) {
            let _ = set.insert(degree);
        }
    }

    fn alternative(&mut self, members: usize, fields: usize, parameters: PortParameters) {
        let front = &mut self.front;
        front.members = front.members.max(members);
        front.fields = front.fields.max(fields);
        front.parameters.coordinates = front.parameters.coordinates.max(parameters.coordinates);
        front.parameters.loss = front.parameters.loss.max(parameters.loss);
    }

    pub fn append(&mut self, axis: &Self) {
        self.degrees
            .resize_with(self.degrees.len().max(axis.degrees.len()), BTreeSet::new);
        for (set, alternatives) in self.degrees.iter_mut().zip(&axis.degrees) {
            set.extend(alternatives);
        }
        self.front.members += axis.front.members;
        self.front.fields += axis.front.fields;
        self.front.parameters.coordinates += axis.front.parameters.coordinates;
        self.front.parameters.loss = self.front.parameters.loss.max(axis.front.parameters.loss);
        self.front.bigint |= axis.front.bigint;
        self.records.extend_from_slice(&axis.records);
        self.product_prices.extend_from_slice(&axis.product_prices);
    }

    pub fn retained(
        &mut self,
        shape: &RetainedMemory,
        layout: &Layout,
    ) -> Result<(), ProofDecodeError> {
        let hosting = &shape.hosting;
        for widths in hosting.members(RoundBatch::Bytecode) {
            self.include(widths);
        }
        let groups = hosting.port_groups(PhaseSite::Ports);
        self.alternative(
            hosting.members(RoundBatch::Bytecode).count(),
            shape.record_fields + shape.ports.fields.iter().sum::<usize>(),
            PortParameters {
                coordinates: phase::elements(&groups),
                loss: phase::loss(&groups),
            },
        );
        let table = PhaseTable::memory_ingress(layout, Role::Single, hosting)?;
        let ingress = MemoryIngress::new(&table, RoundBatch::Bytecode, None)?;
        // Cutting a joined linear draw at the family boundary only increases
        // the suffix error and the number of rounded duplex blocks.
        for event in ingress.events() {
            let Some(price) = event.price else { continue };
            let next = BinaryPhase {
                loss: price.loss,
                bits: price.checked_bits,
                absorbed_blocks: event.inventory.absorbed_blocks,
                squeezed_blocks: event.inventory.squeezed_blocks,
            };
            // Different product domains can require different nonce difficulties.
            // Bound each difficulty separately to preserve its loss per unit work.
            let prices = if event.site == EventSite::Phase(Some(PhaseSite::BinaryRecords)) {
                &mut self.product_prices
            } else {
                &mut self.records
            };
            if let Some(saved) = prices.iter_mut().find(|saved| saved.bits == next.bits) {
                saved.loss = saved.loss.max(next.loss);
                saved.squeezed_blocks = saved.squeezed_blocks.max(next.squeezed_blocks);
                saved.absorbed_blocks = saved.absorbed_blocks.max(next.absorbed_blocks);
            } else {
                prices.push(next);
            }
        }
        Ok(())
    }

    pub fn binary(
        trace: usize,
        layout: &Layout,
        kind: FamilyKind,
        heights: impl Iterator<Item = usize>,
    ) -> Result<Self, Box<dyn Error>> {
        let mut axis = Self::default();
        for height in heights {
            for (_, pointer) in PointerLayout::balanced_for_trace(trace) {
                let binary = BinaryRecordShape::new(kind.code(), height, pointer)?;
                let shape = RetainedMemory::new(trace, layout, [None; 2], [None; 2], &[binary])?;
                axis.retained(&shape, layout)?;
            }
        }
        Ok(axis)
    }

    pub fn classes(axes: &mut [Self; BIGINT_CLASSES], classes: &[MemoryClass]) {
        for (ordinal, axis) in axes.iter_mut().enumerate() {
            for class in classes.iter().filter(|class| class.ordinal == ordinal) {
                axis.front.bigint = true;
                axis.include(&class.degrees);
                if let Some(port) = &class.port {
                    axis.include(&port.widths);
                    axis.alternative(
                        1 + port.members,
                        class.fields + port.fields,
                        PortParameters {
                            coordinates: port.parameters,
                            loss: port.loss,
                        },
                    );
                } else {
                    axis.alternative(1, class.fields, PortParameters::default());
                }
            }
        }
    }

    pub fn integer(&mut self, trace: usize, rank: usize) -> Result<(), Box<dyn Error>> {
        let pointer = m_pointer_ceiling(trace)?;
        for count in 1..=pointer.widths().len() {
            self.include(&vec![RecordRelation::new(count)?.masked_degree(); rank]);
        }
        self.front.fields += PointerCertificate::reads_for_pointer(&pointer);
        self.front.members += 1;
        Ok(())
    }

    pub fn framing(
        &self,
        memory: &mut FixedMemory,
        layout: &Layout,
    ) -> Result<Framing<'_>, ProofDecodeError> {
        let configuration = layout.configuration();
        let occupancy = AddressOccupancy::for_retained(
            configuration.adv(),
            configuration.xgf128(),
            configuration.zicclsm(),
        );
        let role = memory.role;
        let native = memory.native(layout, occupancy)?;
        let (projection, _) = MemoryProjection::with_hosting(
            &Hosting::native(),
            layout,
            role,
            &PortSchedule::default(),
            native,
            0,
        )?;
        let mut prefix = Vec::new();
        for event in projection.ingress(self.front, configuration.m()) {
            let price = event.price.ok_or(ProofDecodeError::ProofShape)?;
            prefix.push(BinaryPhase::scheduled(
                price.loss,
                price.checked_bits,
                event.coordinates,
                event.inventory.absorbed_blocks,
            ));
        }
        prefix.extend_from_slice(&self.records);
        let (mut mixing, _) = projection.mixing(self.front, false);
        mixing.absorbed_blocks +=
            BinaryPhase::bytecode_endpoints(projection.fields, self.front.fields, 0)
                .absorbed_blocks;
        Ok((
            prefix,
            &self.product_prices,
            projection.port_parameters(self.front)?,
            mixing,
            projection.widths,
        ))
    }
}

/// All active readers in wire order, at the top of each height interval.
/// Omitting a family can only shorten protection.
pub fn read_ceiling(
    layout: &Layout,
    role: Role,
    keccak: [Option<usize>; 2],
    straddle: [Option<usize>; 2],
    bigint: [Option<usize>; BIGINT_CLASSES],
) -> Result<Vec<PricedEvent>, Box<dyn Error>> {
    let (plan, _) = projected_port_plan(keccak, bigint)?;
    let straddles = Family::ALL
        .into_iter()
        .zip(straddle)
        .filter_map(|(family, height)| Some((family, height?)))
        .collect::<Vec<_>>();
    let plan = plan
        .with_straddle(&straddles)
        .ok_or(ProofDecodeError::ProofShape)?;
    let mut schedule = PortSchedule::default();
    if !plan.is_empty() {
        schedule
            .groups
            .push(RamProtection::groups(&plan, layout.log_K_ram()));
    }
    let hosting = Hosting::native()
        .with_port_schedule(&schedule)
        .with_pair_reads(layout.configuration().xgf128());
    let table = PhaseTable::memory_ingress(layout, role, &hosting)?;
    let mut read = Vec::new();
    MemoryProjection::read_ingress(&table, plan.fields(true), &mut read)?;
    Ok(read)
}
