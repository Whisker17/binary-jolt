//! The compiled pointer reads of one family at the late batch points and one
//! lane point: the shared source of member read values and endpoint weights.

use super::builder::ColumnLayout;
use super::family::{
    CarryKind, CyclePoint, Functional, PointerSegments, PortError, PortFamily, PortPoints,
};
use super::straddle::StraddleReads;
use crate::points::{EqualityWindows, WordLift};
use crate::stages::link::pointer::port::HeadEntry;
use crate::stages::link::pointer::scalar::{PointerScalar, ScalarPlan};
use crate::stages::link::pointer::shifted::PointerFactorPlan;
use crate::stages::link::pointer::{
    AuxRead, MirrorCertificate, MirrorCoefficients, PointerFactor, PointerLayout,
};
use jolt_field::F128;
use std::borrow::Cow;
use std::ops::Range;
use std::sync::Arc;

/// The common address points and tail-aligned lane points of one port batch.
#[derive(Default)]
pub(super) struct PortTables {
    address: EqualityWindows,
    cycle: [EqualityWindows; 3],
    bound_cycle: Option<Arc<CycleReads>>,
    lift: Option<Arc<WordLift<F128>>>,
    lanes: Vec<EqualityWindows>,
    bits: EqualityWindows,
}

impl PortTables {
    fn lane(&mut self, suffix: usize) -> Result<&mut EqualityWindows, PortError> {
        if self.lanes.len() <= suffix {
            self.lanes.resize_with(suffix + 1, EqualityWindows::default);
        }
        self.lanes
            .get_mut(suffix)
            .ok_or(PortError::Geometry("lane point outside the batch"))
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct ReadPlan {
    pub(super) ports: Vec<Arc<PortShape>>,
    pub(super) columns: ColumnLayout,
    cycle: PointerFactorPlan,
    pub(super) linked: bool,
    #[cfg(test)]
    pub(super) legacy: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct PortShape {
    first: usize,
    pub(super) head: PointerFactorPlan,
    pub(super) entries: Vec<HeadEntry>,
    pub(super) chunks: usize,
    pub(super) lanes: Vec<Range<u8>>,
    pub(super) products: Vec<usize>,
    pub(super) head_order: Vec<usize>,
    pub(super) product_count: usize,
    pub(super) bounds: Vec<(usize, ScalarPlan)>,
    pub(super) address: Option<ScalarPlan>,
    pub(super) padding_all_covered: bool,
}

impl PortShape {
    pub(super) fn scalars(&self) -> impl Iterator<Item = &ScalarPlan> + Clone {
        self.bounds
            .iter()
            .map(|(_, bound)| bound)
            .chain(&self.address)
    }
}

impl ReadPlan {
    pub(super) fn new(family: &PortFamily, linked: bool) -> Result<Self, PortError> {
        let mut ports: Vec<Arc<PortShape>> = Vec::with_capacity(family.bases.len());
        for (port, layout) in family.bases.iter().enumerate() {
            let lane = family.port_lane_bits(port);
            if lane > layout.bits() {
                return Err(PortError::Geometry(
                    "a port length exceeds its lane cube or RAM domain",
                ));
            }
            let words = family.port_words(port);
            let padding_all_covered = family
                .segments
                .bases
                .get(port)
                .is_some_and(|base| padding_all_covered(layout, base));
            // Segment identities belong to the endpoint. Only padding coverage
            // affects the shape of a port's local reads.
            if let Some(shared) = ports.iter().find(|shape| {
                shape.padding_all_covered == padding_all_covered
                    && family.port_lane_bits(shape.first) == lane
                    && family.bases.get(shape.first) == Some(layout)
                    && shape.bounds.iter().map(|(n, _)| n).eq(&words)
            }) {
                ports.push(Arc::clone(shared));
                continue;
            }
            let bounds = words
                .into_iter()
                .map(|words| Ok((words, ScalarPlan::bounds(layout, words - 1)?)))
                .collect::<Result<Vec<_>, PortError>>()?;
            let head = PointerFactorPlan::new(layout, lane);
            let mut products = head.flat_products();
            let mut head_order = Vec::with_capacity(head.count());
            let mut ordinals = vec![None; head.count()];
            for entry in &mut products {
                if let Some(ordinal) = ordinals.get_mut(*entry) {
                    let stored = ordinal.get_or_insert_with(|| {
                        head_order.push(*entry);
                        head_order.len() - 1
                    });
                    *entry = *stored;
                }
            }
            let chunks = layout.chunks().len();
            let product_count = products.len().checked_div(chunks).unwrap_or(1);
            ports.push(Arc::new(PortShape {
                first: port,
                entries: head.entries().collect(),
                chunks,
                lanes: layout
                    .chunks()
                    .iter()
                    .map(|chunk| chunk.bits.start.min(lane) as u8..chunk.bits.end.min(lane) as u8)
                    .collect(),
                products,
                head_order,
                product_count,
                head,
                address: (!bounds.is_empty())
                    .then(|| ScalarPlan::byte_address(layout, &family.ram))
                    .transpose()?,
                bounds,
                padding_all_covered,
            }));
        }
        Ok(Self {
            columns: ColumnLayout::new(family, &ports),
            ports,
            cycle: PointerFactorPlan::new(&family.cycle, 0),
            linked,
            #[cfg(test)]
            legacy: false,
        })
    }

    pub(super) fn port(&self, port: usize) -> Result<&PortShape, PortError> {
        self.ports
            .get(port)
            .map(AsRef::as_ref)
            .ok_or(PortError::Geometry("a read names an absent port"))
    }

    pub(super) fn address(&self, port: usize) -> Result<&ScalarPlan, PortError> {
        self.port(port)?.address.as_ref().ok_or(PortError::Geometry(
            "an address read of a port no flavour uses",
        ))
    }

    pub(super) fn bind(
        self: &Arc<Self>,
        family: &PortFamily,
        points: &PortPoints,
        lane: &[F128],
        mirror: Option<&[Vec<MirrorCoefficients>]>,
        (tables, suffix): (&mut PortTables, usize),
    ) -> Result<PortReads, PortError> {
        if lane.len() != family.lane_bits() {
            return Err(PortError::Geometry(
                "the lane point must span the family cube",
            ));
        }
        let bits = (points.r_bit.len() == 6)
            .then(|| tables.bits.table(&points.r_bit, 0..6).map(Arc::clone))
            .transpose()?;
        let lift = self
            .ports
            .iter()
            .any(|port| port.address.is_some())
            .then(|| {
                let weights: &[F128; 64] = bits
                    .as_ref()
                    .and_then(|bits| bits.as_slice().try_into().ok())
                    .ok_or(PortError::Geometry("a bit point of six coordinates"))?;
                let lift = tables
                    .lift
                    .get_or_insert_with(|| Arc::new(WordLift::from_bit_weights(*weights)));
                Ok::<_, PortError>(Arc::clone(lift))
            })
            .transpose()?;
        let mut address_eq = std::mem::take(&mut tables.address);
        let lane_eq = tables.lane(suffix)?;
        let lanes = Arc::clone(lane_eq.table(lane, 0..lane.len())?);
        let mut ports: Vec<PortPointers> = Vec::with_capacity(self.ports.len());
        for (port, (shape, layout)) in self.ports.iter().zip(&family.bases).enumerate() {
            let base = if let Some(previous) = ports.get(shape.first) {
                Arc::clone(&previous.base)
            } else {
                let lane = lane.get(..family.port_lane_bits(port)).unwrap_or_default();
                let head = shape.head.bind_with_tables(
                    layout,
                    &points.a_ram,
                    lane,
                    &mut address_eq,
                    lane_eq,
                )?;
                let bounds = shape
                    .bounds
                    .iter()
                    .map(|(_, bound)| bound.bind(layout, None))
                    .collect::<Result<_, _>>()?;
                let address = shape
                    .address
                    .as_ref()
                    .map(|address| address.bind(layout, lift.as_deref()))
                    .transpose()?;
                Arc::new(BaseReads {
                    head,
                    bounds,
                    address,
                })
            };
            let certificate = mirror
                .map(|mirror| {
                    let coefficients = mirror
                        .get(port)
                        .ok_or(PortError::Geometry("mirror coefficients per port"))?;
                    Ok::<_, PortError>(MirrorCertificate::new_with_tables(
                        layout,
                        &base.head,
                        &points.a_ram,
                        coefficients.clone(),
                        &mut address_eq,
                    )?)
                })
                .transpose()?;
            ports.push(PortPointers { base, certificate });
        }
        tables.address = address_eq;
        let cycles = if let Some(bound) = tables
            .bound_cycle
            .as_ref()
            .filter(|bound| bound.layout == family.cycle)
        {
            Arc::clone(bound)
        } else {
            let [read, value, link] = &mut tables.cycle;
            let cycle = |point, table| {
                self.cycle.bind_with_tables(
                    &family.cycle,
                    points.cycle(point),
                    &[],
                    table,
                    &mut EqualityWindows::default(),
                )
            };
            let bound = Arc::new(CycleReads {
                layout: family.cycle.clone(),
                read: cycle(CyclePoint::Read, read)?,
                value: cycle(CyclePoint::Value, value)?,
                link: points
                    .r_3
                    .is_some()
                    .then(|| cycle(CyclePoint::Link, link))
                    .transpose()?,
            });
            tables.bound_cycle = Some(Arc::clone(&bound));
            bound
        };
        let base = ports.first().and_then(|port| port.base.address.as_ref());
        Ok(PortReads {
            straddle: StraddleReads::bind(
                family,
                points,
                mirror,
                base,
                &self.cycle,
                lift.as_deref(),
            )?,
            cycles,
            ports,
            bits,
            lanes,
            plan: Arc::clone(self),
            lift,
        })
    }
}

struct BaseReads {
    head: PointerFactor,
    bounds: Vec<PointerScalar>,
    address: Option<PointerScalar>,
}

struct PortPointers {
    base: Arc<BaseReads>,
    certificate: Option<MirrorCertificate>,
}

struct CycleReads {
    layout: PointerLayout,
    read: PointerFactor,
    value: PointerFactor,
    link: Option<PointerFactor>,
}

pub struct PortReads {
    ports: Vec<PortPointers>,
    cycles: Arc<CycleReads>,
    straddle: Option<StraddleReads>,
    pub(super) plan: Arc<ReadPlan>,
    pub(super) lift: Option<Arc<WordLift<F128>>>,
    pub(super) bits: Option<Arc<Vec<F128>>>,
    pub(super) lanes: Arc<Vec<F128>>,
}

impl PortReads {
    /// Binds the pointer reads at the family's lane and batch points.
    pub fn compile(
        family: &PortFamily,
        points: &PortPoints,
        lane: &[F128],
        mirror: Option<&[Vec<MirrorCoefficients>]>,
    ) -> Result<Self, PortError> {
        family.check_ram_origin()?;
        Arc::new(ReadPlan::new(family, points.r_3.is_some())?).bind(
            family,
            points,
            lane,
            mirror,
            (&mut PortTables::default(), lane.len()),
        )
    }

    fn port(&self, port: usize) -> Result<&PortPointers, PortError> {
        self.ports
            .get(port)
            .ok_or(PortError::Geometry("a read names an absent port"))
    }

    pub(crate) fn head(&self, port: usize) -> Result<&PointerFactor, PortError> {
        Ok(&self.port(port)?.base.head)
    }

    #[cfg(test)]
    pub(crate) fn entry(&self, port: usize, entry: usize) -> Result<HeadEntry, PortError> {
        self.plan
            .port(port)?
            .entries
            .get(entry)
            .copied()
            .ok_or(PortError::Geometry("a head read outside its entries"))
    }

    fn scalars(&self, port: usize) -> Result<impl Iterator<Item = &PointerScalar>, PortError> {
        let pointers = &self.port(port)?.base;
        Ok(pointers.bounds.iter().chain(&pointers.address))
    }

    pub(crate) fn address(&self, port: usize) -> Result<&PointerScalar, PortError> {
        self.port(port)?
            .base
            .address
            .as_ref()
            .ok_or(PortError::Geometry(
                "an address read of a port no flavour uses",
            ))
    }

    pub(crate) fn certificate(&self, port: usize) -> Result<&MirrorCertificate, PortError> {
        self.port(port)?
            .certificate
            .as_ref()
            .ok_or(PortError::Geometry(
                "the certificate reads need mirror coefficients",
            ))
    }

    pub(super) fn straddle(&self) -> Result<&StraddleReads, PortError> {
        self.straddle
            .as_ref()
            .ok_or(PortError::Geometry("a straddle read of another family"))
    }

    pub(crate) fn cycle(&self, point: CyclePoint) -> &PointerFactor {
        match point {
            CyclePoint::Read => &self.cycles.read,
            CyclePoint::Value => &self.cycles.value,
            CyclePoint::Link => self.cycles.link.as_ref().unwrap_or(&self.cycles.read),
        }
    }

    pub(crate) fn linked(&self) -> bool {
        self.cycles.link.is_some()
    }

    /// The linear read of a pointer functional, including its public constant;
    /// `None` for word forms and flags, which read no pointer.
    pub fn read(
        &self,
        family: &PortFamily,
        functional: Functional,
    ) -> Result<Option<Cow<'_, AuxRead>>, PortError> {
        let missing = PortError::Geometry("a functional outside the compiled reads");
        let read = match functional {
            Functional::Word(_) | Functional::Flag(_) => return Ok(None),
            Functional::Head { port, entry } => {
                self.head(port)?.reads().get(entry).map(Cow::Borrowed)
            }
            Functional::Carry {
                port,
                chunk,
                kind,
                addend,
            } => self
                .scalars(port)?
                .find_map(|scalar| {
                    let digit = scalar.digits().get(chunk)?;
                    let index = match kind {
                        CarryKind::Generate => digit.generate,
                        CarryKind::Propagate => digit.propagate,
                    };
                    index
                        .filter(|_| digit.addend == addend)
                        .and_then(|index| scalar.reads().get(index))
                })
                .map(Cow::Borrowed),
            Functional::Address { port, chunk, delta } => {
                let address = self.address(port)?;
                address
                    .digits()
                    .get(chunk)
                    .and_then(|digit| if delta { digit.word_delta } else { digit.word })
                    .and_then(|index| address.reads().get(index))
                    .map(Cow::Borrowed)
            }
            Functional::Direct { port, chunk } => self
                .certificate(port)?
                .owned_direct_read(chunk)
                .map(Cow::Borrowed),
            Functional::Mirror { port, chunk } => self
                .certificate(port)?
                .mirrored_read(chunk)
                .map(Cow::Borrowed),
            Functional::Padding { port } => {
                let layout = family.bases.get(port).ok_or(missing.clone())?;
                let base = family.segments.bases.get(port).ok_or(missing.clone())?;
                let cert = self.certificate(port)?;
                if self.plan.port(port)?.padding_all_covered {
                    cert.padding_read().map(Cow::Borrowed)
                } else {
                    let segments = family.padding_segments(port);
                    let blocks: Vec<_> = (base.blocks.iter())
                        .filter(|block| segments.contains(&block.segment))
                        .collect();
                    let holds = |column| {
                        (base.committed_column(layout, column)).is_some_and(|column| {
                            blocks.iter().any(|block| block.columns.contains(&column))
                        })
                    };
                    Some(Cow::Owned(cert.padding_piece(layout, holds)?))
                }
            }
            Functional::Cycle {
                point: CyclePoint::Link,
                ..
            } if !self.linked() => None,
            Functional::Cycle { point, chunk } => {
                self.cycle(point).reads().get(chunk).map(Cow::Borrowed)
            }
            Functional::Straddle(read) => self.straddle()?.read(read).map(Cow::Borrowed),
        };
        read.map(Some).ok_or(missing)
    }

    /// Borrowed fast path for `read`: avoids `Cow` when the functional is backed
    /// directly by stored `AuxRead`s (everything except uncovered `Padding`).
    #[inline]
    pub(super) fn read_ref(&self, functional: Functional) -> Result<Option<&AuxRead>, PortError> {
        let missing = PortError::Geometry("a functional outside the compiled reads");
        let aux = match functional {
            Functional::Word(_) | Functional::Flag(_) => return Ok(None),
            Functional::Head { port, entry } => self.head(port)?.reads().get(entry),
            Functional::Carry {
                port,
                chunk,
                kind,
                addend,
            } => self.scalars(port)?.find_map(|scalar| {
                let digit = scalar.digits().get(chunk)?;
                let index = match kind {
                    CarryKind::Generate => digit.generate,
                    CarryKind::Propagate => digit.propagate,
                };
                index
                    .filter(|_| digit.addend == addend)
                    .and_then(|index| scalar.reads().get(index))
            }),
            Functional::Address { port, chunk, delta } => {
                let address = self.address(port)?;
                address
                    .digits()
                    .get(chunk)
                    .and_then(|digit| if delta { digit.word_delta } else { digit.word })
                    .and_then(|index| address.reads().get(index))
            }
            Functional::Direct { port, chunk } => self.certificate(port)?.owned_direct_read(chunk),
            Functional::Mirror { port, chunk } => self.certificate(port)?.mirrored_read(chunk),
            Functional::Padding { port } => {
                if self.plan.port(port)?.padding_all_covered {
                    self.certificate(port)?.padding_read()
                } else {
                    return Ok(None);
                }
            }
            Functional::Cycle {
                point: CyclePoint::Link,
                ..
            } if !self.linked() => return Ok(None),
            Functional::Cycle { point, chunk } => self.cycle(point).reads().get(chunk),
            Functional::Straddle(read) => self.straddle()?.read(read),
        };
        Ok(Some(aux.ok_or(missing)?))
    }

    /// Returns only the public constant of a pointer functional without
    /// constructing `Cow<AuxRead>` or cloning `Arc` storage.
    #[inline]
    pub(super) fn constant(
        &self,
        family: &PortFamily,
        functional: Functional,
    ) -> Result<F128, PortError> {
        if let Some(aux) = self.read_ref(functional)? {
            return Ok(aux.constant());
        }
        if matches!(functional, Functional::Padding { .. }) {
            let missing = PortError::Geometry("a functional outside the compiled reads");
            return Ok(self.read(family, functional)?.ok_or(missing)?.constant());
        }
        Ok(F128::from_raw(0))
    }
}

/// O(blocks log blocks) check that every padding indicator lies in `base.blocks`.
fn padding_all_covered(layout: &PointerLayout, base: &PointerSegments) -> bool {
    if base.chunks.len() != layout.chunks().len() {
        return false;
    }
    if base.chunks.is_empty() || base.packed_start(layout).is_some() {
        return true;
    }
    let mut intervals: Vec<(usize, usize)> = base
        .blocks
        .iter()
        .filter(|b| !b.columns.is_empty())
        .map(|b| (b.columns.start, b.columns.end))
        .collect();
    if intervals.is_empty() {
        return false;
    }
    intervals.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(intervals.len());
    for (s, e) in intervals {
        if let Some(last) = merged.last_mut() {
            if s <= last.1 {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged.push((s, e));
    }
    if layout.is_affine() {
        base.chunks.iter().all(|chunk| {
            let idx = merged.partition_point(|&(s, _)| s <= chunk.start);
            idx > 0
                && merged
                    .get(idx - 1)
                    .is_some_and(|&(s, e)| s <= chunk.start && chunk.end <= e)
        })
    } else {
        base.chunks.iter().all(|chunk| {
            if chunk.is_empty() {
                return false;
            }
            let idx = merged.partition_point(|&(s, _)| s <= chunk.start);
            idx > 0
                && merged
                    .get(idx - 1)
                    .is_some_and(|&(s, e)| s <= chunk.start && chunk.start < e)
        })
    }
}
