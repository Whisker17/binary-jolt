use std::error::Error;

use binary_jolt_arith::{
    family::capacity::{RecordEntries, RecordEntry, RecordType},
    keccak::KeccakPartition,
    straddle::Family,
    Layout,
};

use super::{AddressOccupancy, FixedMemory, MemoryProjection};
use crate::error::ProofDecodeError;
use crate::hosting::Hosting;
use crate::stages::link::binary::BinaryRecordShape;
use crate::stages::link::keccak_port::KeccakPortShape;
use crate::stages::memory::read::{RamPortFields, RamPortPlan};
use crate::stages::reduce::ports::{PortGeometry, PortSchedule, TileTable};
use crate::stages::router::cycles::ports::PortLinks;
use crate::statement::straddle::straddle_geometry;
use crate::test_utils::grind_audit::projection::PricedEvent;

/// Geometry of the retained families on one RAM split.
pub struct RetainedMemory {
    pub(super) hosting: Hosting,
    pub(super) ports: PortSchedule,
    fields: RamPortFields,
    pub(super) record_fields: usize,
    occupancy: AddressOccupancy,
    widths: Vec<u8>,
}

impl RetainedMemory {
    pub fn new(
        trace: usize,
        layout: &Layout,
        keccak: [Option<usize>; 2],
        straddle: [Option<usize>; 2],
        binary: &[BinaryRecordShape],
    ) -> Result<Self, Box<dyn Error>> {
        let shapes = KeccakPartition::ALL
            .into_iter()
            .zip(keccak)
            .filter_map(|(partition, records)| {
                Some(KeccakPortShape::with_records(
                    partition, records?, trace, layout,
                ))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let (ports, fields) = project_ports(trace, layout, &shapes, straddle)?;
        let mut hosting = Hosting::native();
        hosting.set_keccak_phases(shapes.iter());
        hosting.place_keccak_members(shapes.iter())?;
        hosting.place_binary_members(binary)?;
        let occupancy = AddressOccupancy::for_retained(
            !binary.is_empty(),
            hosting.has_pair_reads(),
            straddle.into_iter().any(|height| height.is_some()),
        );
        Ok(Self {
            hosting: hosting.with_port_schedule(&ports),
            ports,
            fields,
            record_fields: shapes
                .iter()
                .map(|shape| shape.link_outputs().len())
                .sum::<usize>()
                + binary
                    .iter()
                    .map(BinaryRecordShape::record_outputs)
                    .sum::<usize>(),
            occupancy,
            widths: layout.ram_ra().iter().map(|chunk| chunk.bits()).collect(),
        })
    }

    pub fn on_bytecode(
        &self,
        memory: &mut FixedMemory,
        layout: &Layout,
        read: &mut Vec<PricedEvent>,
    ) -> Result<MemoryProjection, ProofDecodeError> {
        if self
            .widths
            .iter()
            .copied()
            .ne(layout.ram_ra().iter().map(|chunk| chunk.bits()))
        {
            return Err(ProofDecodeError::ProofShape);
        }
        let role = memory.role;
        let native = memory.native(layout, self.occupancy)?;
        let (projection, table) = MemoryProjection::with_hosting(
            &self.hosting,
            layout,
            role,
            &self.ports,
            native,
            self.record_fields,
        )?;
        MemoryProjection::read_ingress(&table, self.fields, read)?;
        Ok(projection)
    }
}

pub(in crate::test_utils::grind_audit) fn project_ports(
    trace: usize,
    layout: &Layout,
    keccak: &[KeccakPortShape],
    straddle: [Option<usize>; 2],
) -> Result<(PortSchedule, RamPortFields), Box<dyn Error>> {
    let exponents = keccak
        .iter()
        .map(|shape| {
            Ok((
                RamPortPlan::keccak_family(shape.partition()),
                u8::try_from(shape.record_bits() + 1)?,
            ))
        })
        .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
    let plan = RamPortPlan::of_configuration(layout.configuration(), &exponents)
        .ok_or(ProofDecodeError::ProofShape)?;
    let links = PortLinks::new(&plan, &exponents).ok_or(ProofDecodeError::ProofShape)?;
    let mut families = keccak
        .iter()
        .zip(plan.families())
        .map(|(shape, planned)| {
            Ok(PortGeometry {
                id: planned.id,
                family: shape.port_family(planned.lowering.clone(), layout.clone())?,
                rects: Vec::new(),
            })
        })
        .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
    let straddles = Family::ALL
        .into_iter()
        .zip(straddle)
        .filter_map(|(family, records)| Some((family, records?)))
        .collect::<Vec<_>>();
    let plan = plan
        .with_straddle(&straddles)
        .ok_or(ProofDecodeError::ProofShape)?;
    for (family, records) in straddles {
        let capacity = 1_u32
            .checked_shl(u32::try_from(records)?)
            .ok_or(ProofDecodeError::ProofShape)?;
        let class = match family {
            Family::StraddleLoad => RecordType::StraddleLoad(0),
            Family::StraddleStore => RecordType::StraddleStore(0),
        };
        let entries = RecordEntries::new([RecordEntry::new(class, capacity, Some(capacity))?])?;
        families.push(straddle_geometry(
            family,
            records,
            trace,
            layout,
            Vec::new(),
            TileTable::straddle(&entries, family)?,
        )?);
    }
    let ports = PortSchedule::project(&families, &plan, &links)?;
    Ok((ports, plan.fields(true)))
}
