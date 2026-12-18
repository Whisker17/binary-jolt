//! Xbigint port tiles on the unified placement (`docs/book/src/05-layout.md`):
//! each port-mode class appends its RAM base blocks and its `Δ_C`
//! segment after its call pointer, and its `PortGeometry` is read off the
//! placed rectangles.

use super::*;
use crate::bitz::bigint::{BigintPlacement, BigintPortTiles};
use crate::stages::memory::read::ports::RamPortFamily;
use crate::stages::reduce::ports::{
    ClassId, FlavourLowering, PointerSegment, PointerSegments, PortFamily, PortGeometry,
    PortSegments, Selector, TileTable, WordSegment, WordSource,
};
#[cfg(feature = "test-utils")]
use crate::stages::{memory::read::RamPortFields, reduce::ports::PortContribution};
use binary_jolt_arith::family::{capacity::ranges, segments::Rect};
use binary_jolt_arith::integer::placement::indicator_blocks;
use binary_jolt_isa::{BigintFlavour, PortCall};
#[cfg(feature = "test-utils")]
use jolt_verifier::VerifierError;
use std::ops::Range;

/// A class's port tiles as data: `ports` RAM bases of the statement's RAM
/// pointer and one `Δ_C` segment of `words` words in `2^lane_bits` lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PortShape {
    pub(super) ports: usize,
    pub(super) words: usize,
    pub(super) lane_bits: u32,
}

impl PortShape {
    /// The written port and tile shape of an Xbigint plan family; `ν` is the
    /// written port's lane bits in the lowering.
    fn of(family: &RamPortFamily) -> Result<(usize, Self), DomainError> {
        let lowering = &family.lowering;
        let (_, writer, written) = (lowering.active())
            .find(|(_, _, port)| port.increment.is_some())
            .ok_or(DomainError::Geometry)?;
        let shape = Self {
            ports: lowering.ports(),
            words: written.words,
            lane_bits: lowering.capacity(writer).trailing_zeros(),
        };
        Ok((writer, shape))
    }

    /// All rank spans of each RAM block precede the writer's increment spans.
    pub(super) fn append(
        self,
        capacity: u64,
        log_K_ram: usize,
        prefix: &mut Vec<PrefixEntry>,
    ) -> Range<usize> {
        let first = prefix.len();
        for _ in 0..self.ports {
            for block in 0..log_K_ram {
                prefix.extend(spans(capacity).map(|capacity_log| PrefixEntry::RamBlock {
                    capacity_log,
                    block,
                }));
            }
        }
        prefix.extend(spans(capacity).map(|log| {
            PrefixEntry::Segment(PrefixSegment {
                exponent: log + 6 + self.lane_bits,
                packed_read: true,
            })
        }));
        first..prefix.len()
    }
}

/// A live class in port mode: its validated capacity `m_c`, and its plan
/// family's base count, written port and written words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PortClass {
    ordinal: usize,
    capacity: u64,
    capacity_log: u32,
    shape: PortShape,
    writer: usize,
}

const EMPTY_PORT_CLASS: PortClass = PortClass {
    ordinal: 0,
    capacity: 0,
    capacity_log: 0,
    shape: PortShape {
        ports: 0,
        words: 0,
        lane_bits: 0,
    },
    writer: 0,
};

pub(super) struct LivePortClasses {
    entries: [PortClass; BIGINT_CLASSES],
    len: usize,
}

impl LivePortClasses {
    pub(super) fn as_slice(&self) -> &[PortClass] {
        self.entries.get(..self.len).unwrap_or(&[])
    }
}

/// A class's appended port segments before placement.
pub(super) struct ClassTiles {
    segments: Range<usize>,
    class: PortClass,
}

impl ClassTiles {
    /// Materializes each RAM base on the selected `layout`'s widths together
    /// with its placed block rectangles.
    pub(super) fn placed(
        self,
        rects: &[Rect],
        base: &Pointer,
    ) -> Result<BigintPortTiles, DomainError> {
        let rects = rects.get(self.segments).ok_or(DomainError::Geometry)?;
        let capacity = self.class.capacity;
        let spans = capacity.count_ones() as usize;
        let blocks = BigintPointer::base_blocks_for(base).count() * spans;
        let (rects, delta) = rects
            .split_at_checked(blocks * self.class.shape.ports)
            .ok_or(DomainError::Geometry)?;
        if delta.len() != spans {
            return Err(DomainError::Geometry);
        }
        let bases = rects
            .chunks_exact(blocks.max(1))
            .map(|rects| BigintPointer::placed_base(base.clone(), capacity, rects))
            .collect::<Option<_>>()
            .ok_or(DomainError::Geometry)?;
        Ok(BigintPortTiles {
            bases,
            delta: delta.to_vec(),
            writer: self.class.writer,
            words: self.class.shape.words,
            lane_bits: self.class.shape.lane_bits,
            capacity_log: self.class.capacity_log,
        })
    }
}

pub(super) fn ram_base_pointer(layout: &Layout) -> Result<Pointer, DomainError> {
    Pointer::from_widths(ram_widths(layout).collect()).map_err(|_| DomainError::Geometry)
}

/// The class ordinal of an Xbigint plan family; each class is its own family.
fn xbigint_ordinal(family: &RamPortFamily) -> Option<usize> {
    match family.lowering.flavours() {
        [FlavourLowering {
            call: PortCall::Bigint(flavour),
            ..
        }] => Some(usize::from(flavour.index())),
        _ => None,
    }
}

/// The port family's record cube has height Q(B).
pub(super) fn capacity_log(capacity: u64) -> Option<u32> {
    Some(capacity.checked_sub(1)?.bit_width())
}

/// The chunk widths of the layout's RAM address columns, chunk 0 first.
fn ram_widths(layout: &Layout) -> impl ExactSizeIterator<Item = u32> + '_ {
    layout.ram_ra().iter().map(|chunk| u32::from(chunk.bits()))
}

impl FamilyDescriptor {
    /// Each present class has one port family, including classes with no live records.
    pub(super) fn place_bigint_ports(
        &mut self,
        native: &BigintNativePlacement,
        header: &BigintHeader,
        bigint_records: u64,
        ports: &[PortClass],
        prepared: Option<&CutPorts>,
    ) -> Result<(), BinaryJoltVerifierError> {
        let log_K_ram = self.layout.log_K_ram();
        let mut ports = ports.iter();
        self.place_classes(
            native,
            header,
            bigint_records,
            prepared,
            |class, base, prefix| {
                let port = (ports.next())
                    .filter(|port| port.ordinal == class.ordinal && port.capacity == class.capacity)
                    .ok_or(DomainError::Geometry)?;
                let segments = port.shape.append(port.capacity, log_K_ram, prefix);
                class.ports = Some(ClassTiles {
                    segments: segments.start - base..segments.end - base,
                    class: *port,
                });
                Ok(())
            },
        )
    }
}

fn xbigint_families<'a>(
    plan: &'a RamPortPlan,
    records: &'a [usize],
) -> impl Iterator<Item = (usize, &'a RamPortFamily, usize)> {
    plan.families()
        .iter()
        .zip(records)
        .filter_map(|(family, &records)| Some((xbigint_ordinal(family)?, family, records)))
}

pub(super) fn live_classes(
    classes: &[PortClass],
    header: &BigintHeader,
) -> Result<LivePortClasses, DomainError> {
    let mut out = LivePortClasses {
        entries: [EMPTY_PORT_CLASS; BIGINT_CLASSES],
        len: 0,
    };
    for (ordinal, live) in present_classes(0.., &header.counts) {
        let class = classes
            .get(ordinal)
            .filter(|class| class.ordinal == ordinal)
            .ok_or(DomainError::Geometry)?;
        let slot = out.entries.get_mut(out.len).ok_or(DomainError::Geometry)?;
        *slot = PortClass {
            capacity: live,
            capacity_log: admitted_capacity(live)?,
            ..*class
        };
        out.len += 1;
    }
    Ok(out)
}

fn admitted_capacity(live: u64) -> Result<u32, DomainError> {
    capacity_log(live)
        .filter(|&m| m <= u32::from(LOG_T_MAX))
        .ok_or(DomainError::Declarations)
}

/// Pairs each live class of a validated header with its plan family, in
/// order, whose `e_P` is `m_c + 1`; a leftover on either side rejects.
pub(super) fn port_classes(
    plan: &RamPortPlan,
    records: &[usize],
    header: &BigintHeader,
) -> Result<Vec<PortClass>, DomainError> {
    let mut planned = xbigint_families(plan, records);
    let mut classes = Vec::new();
    for (ordinal, live) in present_classes(0.., &header.counts) {
        let (planned, family, records) = planned.next().ok_or(DomainError::Geometry)?;
        let capacity_log = admitted_capacity(live)?;
        if planned != ordinal || records != capacity_log as usize {
            return Err(DomainError::Geometry);
        }
        let (writer, shape) = PortShape::of(family)?;
        classes.push(PortClass {
            ordinal,
            capacity: live,
            capacity_log,
            shape,
            writer,
        });
    }
    if planned.next().is_some() {
        return Err(DomainError::Geometry);
    }
    Ok(classes)
}

/// `(family, e_P = m_c + 1)` of each live class in `counts`, in class
/// order. A record exponent above `LOG_T_MAX` fails admission.
pub(in crate::statement) fn class_exponents(
    counts: &BigintCounts,
) -> impl Iterator<Item = Result<(usize, u8), DomainError>> + '_ {
    present_classes(BigintFlavour::all(), counts).map(|(flavour, live)| {
        let exponent =
            u8::try_from(admitted_capacity(live)? + 1).map_err(|_| DomainError::Declarations)?;
        Ok((RamPortPlan::family(PortCall::Bigint(flavour)), exponent))
    })
}

impl<S: BitsCommitmentScheme> CheckedInputs<'_, S> {
    pub(super) fn xbigint_families(&self) -> impl Iterator<Item = (usize, &RamPortFamily, usize)> {
        xbigint_families(&self.ports, &self.port_records)
    }

    /// Admits the port geometry of every Xbigint plan family, derived from its
    /// class's placed tiles, beside `others` (the Keccak fixture geometry),
    /// in key order, under the read batch's protection choice. The current
    /// plan's Xbigint families and the placed port classes pair in order and
    /// must agree on ordinal, `e_P`, ports, written port and words.
    pub fn with_xbigint_port_families(
        self,
        mut others: Vec<PortGeometry>,
        protected: bool,
    ) -> Result<Self, BinaryJoltVerifierError> {
        self.families.append_bigint_port_geometries(
            &self.ports,
            &self.port_records,
            &mut others,
        )?;
        self.with_port_families(others, protected)
    }
}

impl FamilyDescriptor {
    pub(in crate::statement) fn xbigint_port_geometries(
        &self,
        plan: &RamPortPlan,
        records: &[usize],
    ) -> Result<Vec<PortGeometry>, BinaryJoltVerifierError> {
        let mut geometries = self.port_geometries(plan)?;
        self.append_bigint_port_geometries(plan, records, &mut geometries)?;
        Ok(geometries)
    }

    fn append_bigint_port_geometries(
        &self,
        plan: &RamPortPlan,
        records: &[usize],
        others: &mut Vec<PortGeometry>,
    ) -> Result<(), BinaryJoltVerifierError> {
        let base = Pointer::from_widths(ram_widths(self.layout()).collect())
            .map_err(|_| DomainError::Geometry)?;
        let placed = self
            .bigint_placement()
            .map_or(&[][..], BigintPlacement::classes);
        let mut classes = placed.iter();
        for (ordinal, family, records) in xbigint_families(plan, records) {
            let class = classes.next().ok_or(DomainError::Geometry)?;
            let tiles = class.ports().ok_or(DomainError::Geometry)?;
            let (writer, shape) = PortShape::of(family)?;
            if class.ordinal() != ordinal
                || records != tiles.capacity_log() as usize
                || capacity_log(class.capacity()) != Some(tiles.capacity_log())
                || tiles.deltas().len() != class.capacity().count_ones() as usize
                || shape.ports != tiles.bases().len()
                || shape.words != tiles.words()
                || shape.lane_bits != tiles.lane_bits()
                || writer != tiles.writer()
            {
                return Err(DomainError::Geometry.into());
            }
            let pointer = class.pointer().ok_or(DomainError::Geometry)?;
            let port = PortClass {
                ordinal,
                capacity: class.capacity(),
                capacity_log: tiles.capacity_log(),
                shape,
                writer,
            };
            let geometry = port_family(
                family,
                port,
                class.live(),
                pointer.pointer(),
                &base,
                self.layout(),
            )?;
            let rects = std::iter::once(pointer)
                .chain(tiles.bases())
                .flat_map(|pointer| pointer.blocks().iter().map(|block| block.rect()))
                .chain(tiles.deltas().iter().copied())
                .collect();
            others.push(PortGeometry {
                id: family.id,
                family: geometry,
                rects,
            });
        }
        if classes.next().is_some() {
            return Err(DomainError::Geometry.into());
        }
        others.sort_by_key(|geometry| geometry.id);
        Ok(())
    }
}

fn port_family(
    planned: &RamPortFamily,
    port: PortClass,
    live: u64,
    pointer: &Pointer,
    base: &Pointer,
    ram: &Layout,
) -> Result<PortFamily, BinaryJoltVerifierError> {
    let PortClass {
        ordinal,
        capacity,
        capacity_log,
        shape,
        writer,
    } = port;
    let affine = |pointer: &Pointer| {
        PointerLayout::affine_digits(pointer.widths().iter().map(|&width| width as usize))
            .map_err(|_| DomainError::Geometry)
    };
    let cycle = affine(pointer)?;
    let bases = vec![affine(base)?; shape.ports];
    let segments = PortSegments::bigint(&cycle, &bases, writer, shape.lane_bits as usize);
    let records = capacity_log as usize;
    let live = u32::try_from(live).map_err(|_| DomainError::Geometry)?;
    let capacity = u32::try_from(capacity).map_err(|_| DomainError::Geometry)?;
    let ordinal = ClassId::try_from(ordinal).map_err(|_| DomainError::Geometry)?;
    let selector =
        TileTable::with_capacity(ordinal, live, capacity).map_err(|_| DomainError::Geometry)?;
    Ok(PortFamily {
        lowering: planned.lowering.clone(),
        records,
        selector: Selector::Tiles(selector),
        cycle,
        bases,
        ram: ram.clone(),
        segments,
    })
}

impl PortSegments {
    /// Wire order for an Xbigint class with affine pointers: cycle, each RAM
    /// base, then the writer's increment tile.
    pub fn bigint(
        cycle: &PointerLayout,
        bases: &[PointerLayout],
        writer: usize,
        lane_bits: usize,
    ) -> Self {
        let mut next = 0;
        let width = cycle
            .chunks()
            .iter()
            .map(|chunk| chunk.columns.len() as u64)
            .sum();
        let cycle = pointer_segments(
            cycle,
            &mut next,
            ranges(width).map(|(first, log)| (first as usize, log)),
        );
        let bases = bases
            .iter()
            .map(|base| {
                let blocks =
                    indicator_blocks(base.chunks().iter().map(|chunk| chunk.bits.len() as u32));
                pointer_segments(base, &mut next, blocks)
            })
            .collect();
        let increment = WordSegment {
            segment: next,
            first_lane: 0,
            lane_bits,
        };
        Self {
            words: vec![(WordSource::Increment(writer), increment)],
            flags: None,
            cycle,
            bases,
        }
    }
}

/// A block `(first, k)` holds `2^k` committed columns after the flag columns.
fn pointer_segments(
    layout: &PointerLayout,
    next: &mut usize,
    blocks: impl Iterator<Item = (usize, u32)>,
) -> PointerSegments {
    let offset = layout.flag_columns().end;
    PointerSegments {
        chunks: (layout.chunks().iter())
            .map(|chunk| chunk.columns.clone())
            .collect(),
        blocks: blocks
            .map(|(first, log_width)| {
                let segment = *next;
                *next += 1;
                let columns = BigintPointer::block_columns(first, log_width);
                PointerSegment {
                    segment,
                    columns: offset + columns.start..offset + columns.end,
                }
            })
            .collect(),
    }
}

#[cfg(feature = "test-utils")]
impl FamilyDescriptor {
    pub(crate) fn project_bigint_port(
        layout: &Layout,
        pointer: &Pointer,
        ordinal: usize,
        live: u64,
        fields: Option<RamPortFields>,
        prefix: &mut Vec<PrefixEntry>,
    ) -> Result<Option<PortContribution>, BinaryJoltVerifierError> {
        use crate::stages::router::cycles::ports::ClassLink;

        let flavour = u8::try_from(ordinal)
            .ok()
            .and_then(BigintFlavour::from_index)
            .ok_or(DomainError::Geometry)?;
        let id = RamPortPlan::family(PortCall::Bigint(flavour));
        let height = capacity_log(live)
            .and_then(|height| u8::try_from(height).ok())
            .ok_or(DomainError::Geometry)?;
        let plan = RamPortPlan::of_configuration(layout.configuration(), &[(id, height + 1)])
            .ok_or(DomainError::Geometry)?;
        let [planned] = plan.families() else {
            return Err(DomainError::Geometry.into());
        };
        let (writer, shape) = PortShape::of(planned)?;
        let port = PortClass {
            ordinal,
            capacity: live,
            capacity_log: u32::from(height),
            shape,
            writer,
        };
        let _ = shape.append(port.capacity, layout.log_K_ram(), prefix);
        let Some(fields) = fields else {
            return Ok(None);
        };
        let base = Pointer::from_widths(ram_widths(layout).collect())
            .map_err(|_| DomainError::Geometry)?;
        let family = port_family(planned, port, live, pointer, &base, layout)?;
        let link = ClassLink::new(flavour, usize::from(height)).ok_or(DomainError::Geometry)?;
        let links = PortLinks {
            flags: Vec::new(),
            classes: vec![link],
        };
        PortContribution::project(
            &PortGeometry {
                id,
                family,
                rects: Vec::new(),
            },
            fields,
            &links,
        )
        .map(Some)
        .map_err(|error| VerifierError::from(error).into())
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "test fixtures use admitted placement inputs"
)]
mod tests;
