//! The ordered endpoint fields of a port family.

use super::direction::WordForm;
use super::family::{
    CarryKind, CyclePoint, Functional, Pointer, PointerSegment, PointerSegments, PortError,
    PortFamily, PortPoints, Selector,
};
use super::linear::{linear, Kind as LinearKind, Linear, Support};
use super::reads::{PortReads, ReadPlan};
use super::straddle::StraddleRead;
use crate::points::equality_table;
use crate::stages::link::pointer::PointerLayout;
use crate::stages::reduce::cycles::family::SharedTable;
use jolt_field::{Zero, F128};
use std::borrow::Cow;
use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::Arc;

/// One segment's part of a field: its local linear weights, after the
/// public constant is removed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SegmentRead {
    pub segment: usize,
    pub weights: SegmentWeights,
}

/// A segment read's local weights.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SegmentWeights {
    /// One weight per local column.
    Columns(Vec<F128>),
    /// A full block inside the backing pointer weights.
    SharedColumns(SharedTable),
    /// A word segment's weight `bits[z]·lanes[ℓ]` at local column `z + 64ℓ`.
    Words {
        bits: Arc<Vec<F128>>,
        lanes: Arc<Vec<F128>>,
    },
}

impl SegmentWeights {
    /// The weights in local column order.
    pub fn values(&self) -> Box<dyn Iterator<Item = F128> + '_> {
        match self {
            Self::Columns(weights) => Box::new(weights.iter().copied()),
            Self::SharedColumns(table) => {
                if table.is_dense() {
                    Box::new(table.entries().iter().copied())
                } else {
                    let leading = table.offset();
                    let slice = table.slice();
                    let trailing = table.len() - leading - slice.len();
                    Box::new(
                        std::iter::repeat_n(F128::zero(), leading)
                            .chain(slice.iter().copied())
                            .chain(std::iter::repeat_n(F128::zero(), trailing)),
                    )
                }
            }
            Self::Words { bits, lanes } => Box::new(
                lanes
                    .iter()
                    .flat_map(move |&lane| bits.iter().map(move |&bit| bit * lane)),
            ),
        }
    }
}

pub(super) struct DeferredPortEnd {
    pub(super) reads: PortReads,
    pub(super) groups: Arc<EndpointPlan>,
}

#[derive(Clone)]
pub(crate) struct DeferredEnd(pub(super) Arc<DeferredPortEnd>);

impl Debug for DeferredEnd {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("DeferredEnd").finish_non_exhaustive()
    }
}

impl PartialEq for DeferredEnd {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for DeferredEnd {}

/// One sent field: its linear part as one read per segment of nonzero
/// symbolic support, in segment order, and every functional whose semantic
/// value is that part plus the functional's own public constant, first use first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EndpointField {
    pub reads: Vec<SegmentRead>,
    pub functionals: Vec<(Functional, F128)>,
    pub(crate) deferred: Option<DeferredEnd>,
}

impl EndpointField {
    pub(super) fn deferred(end: DeferredEnd) -> Self {
        Self {
            reads: Vec::new(),
            functionals: Vec::new(),
            deferred: Some(end),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct EndpointPlan {
    linked: bool,
    fields: Vec<FieldIndex>,
    aliases: Vec<Alias>,
    blocks: Vec<PointerSegment>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct FieldIndex {
    first: Functional,
    aliases: Option<usize>,
    tail: Option<usize>,
    blocks: Range<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Alias {
    key: Functional,
    next: Option<usize>,
}

pub(super) struct FieldView<'a> {
    pub(super) first: &'a Functional,
    aliases: Aliases<'a>,
    pub(super) blocks: &'a [PointerSegment],
}

impl FieldView<'_> {
    pub(super) fn keys(&self) -> impl Iterator<Item = &Functional> + '_ {
        std::iter::once(self.first).chain(self.aliases.clone())
    }
}

#[derive(Clone)]
struct Aliases<'a> {
    list: &'a [Alias],
    next: Option<usize>,
}

impl<'a> Iterator for Aliases<'a> {
    type Item = &'a Functional;

    fn next(&mut self) -> Option<Self::Item> {
        let alias = self.list.get(self.next?)?;
        self.next = alias.next;
        Some(&alias.key)
    }
}

impl EndpointPlan {
    pub(super) fn linked(&self) -> bool {
        self.linked
    }

    pub(super) fn len(&self) -> usize {
        self.fields.len()
    }

    pub(super) fn fields(&self) -> impl Iterator<Item = FieldView<'_>> {
        self.fields.iter().filter_map(|field| {
            Some(FieldView {
                first: &field.first,
                aliases: Aliases {
                    list: &self.aliases,
                    next: field.aliases,
                },
                blocks: self.blocks.get(field.blocks.clone())?,
            })
        })
    }

    #[inline(always)]
    pub(super) fn each_key(&self, mut visit: impl FnMut(&Functional)) {
        for field in &self.fields {
            visit(&field.first);
            let aliases = Aliases {
                list: &self.aliases,
                next: field.aliases,
            };
            for alias in aliases {
                visit(alias);
            }
        }
    }

    pub(super) fn words(&self) -> impl Iterator<Item = WordForm> + '_ {
        self.fields().filter_map(|field| {
            if let Functional::Word(form) = field.first {
                Some(*form)
            } else {
                None
            }
        })
    }

    #[inline]
    fn add(&mut self, key: Functional, blocks: Range<usize>) {
        self.fields.push(FieldIndex {
            first: key,
            aliases: None,
            tail: None,
            blocks,
        });
    }

    #[inline(always)]
    fn add_linear(
        &mut self,
        key: Functional,
        linear: Linear<'_>,
        indices: &mut [Option<NonZeroUsize>],
        blocks: &BlockRuns<'_>,
        chunk: usize,
    ) -> Result<(), PortError> {
        let support = linear.support();
        if support.is_empty() {
            return Ok(());
        }
        if let Some(entry) = linear
            .alias_index()
            .and_then(|class| indices.get_mut(class))
        {
            if let Some(index) = *entry {
                let group = self
                    .fields
                    .get_mut(index.get() - 1)
                    .ok_or(PortError::Geometry("a field outside the grouping"))?;
                let next = self.aliases.len();
                if let Some(tail) = group.tail.and_then(|tail| self.aliases.get_mut(tail)) {
                    tail.next = Some(next);
                } else {
                    group.aliases = Some(next);
                }
                self.aliases.push(Alias { key, next: None });
                group.tail = Some(next);
                return Ok(());
            }
            *entry = NonZeroUsize::new(self.fields.len() + 1);
        }
        let range = blocks.block_range(&support, chunk, &mut self.blocks)?;
        self.add(key, range);
        Ok(())
    }
}

impl PortFamily {
    /// The functionals the members open in endpoint order, grouped by sent field.
    pub fn fields(&self, reads: &PortReads) -> Result<Vec<Vec<Functional>>, PortError> {
        Ok(self
            .grouped(&reads.plan)?
            .fields()
            .map(|field| field.keys().copied().collect())
            .collect())
    }

    /// One entry per distinct linear part, first use first; a read whose
    /// linear part is constant is evaluated locally and sends no field.
    pub(super) fn grouped(&self, reads: &ReadPlan) -> Result<EndpointPlan, PortError> {
        let words = self.word_functionals();
        let capacity = words.len()
            + self.lowering.flags()
            + 6 * self.cycle.chunks().len()
            + reads
                .ports
                .iter()
                .map(|port| port.entries.len() + port.chunks * 6 + 1)
                .sum::<usize>();
        // Ordered intervals have at most chunks + blocks intersections.
        // Padding can contribute one additional copy of each block.
        let block_capacity = std::iter::once(&self.segments.cycle)
            .chain(&self.segments.bases)
            .map(|pointer| pointer.chunks.len() + 2 * pointer.blocks.len())
            .sum();
        let mut groups = EndpointPlan {
            linked: reads.linked,
            fields: Vec::with_capacity(capacity),
            aliases: Vec::new(),
            blocks: Vec::with_capacity(block_capacity),
        };
        let runs = PointerRuns::new(self, &mut groups.blocks);
        for &form in &words {
            groups.add(Functional::Word(form), 0..0);
        }
        if self.selector == Selector::Flags {
            for flag in self.lowering.active_flavours() {
                groups.add(Functional::Flag(flag), 0..0);
            }
        }
        let missing = PortError::Geometry("a pointer functional outside the layout");
        let mut carries = Vec::new();
        for (port, base) in self.bases.iter().enumerate() {
            let shape = reads.port(port)?;
            let blocks = runs.of(Pointer::Base(port))?;
            let mut entries = shape.entries.iter().peekable();
            let scalars = shape.scalars();
            let address = shape
                .address
                .as_ref()
                .filter(|_| self.lowering.straddle_family().is_none());
            let digits = base
                .chunks()
                .iter()
                .zip(&shape.lanes)
                .zip(shape.head.direct_reads());
            for (chunk, ((descriptor, lanes), direct)) in digits.enumerate() {
                let index = &mut [None; 15];
                let read = |kind| linear(descriptor, base.is_affine(), 1 << lanes.len(), kind);
                while let Some(entry) = entries.next_if(|entry| entry.chunk == chunk) {
                    let key = Functional::Head {
                        port,
                        entry: entry.read,
                    };
                    groups.add_linear(
                        key,
                        read(LinearKind::Head {
                            incoming: entry.incoming,
                            outgoing: entry.outgoing,
                        }),
                        index,
                        blocks,
                        chunk,
                    )?;
                }
                carries.clear();
                for digit in scalars
                    .clone()
                    .filter_map(|scalar| scalar.digits().get(chunk))
                {
                    for (kind, read_index) in [
                        (CarryKind::Generate, digit.generate),
                        (CarryKind::Propagate, digit.propagate),
                    ] {
                        let carry = (kind, digit.addend);
                        if read_index.is_some() && !carries.contains(&carry) {
                            carries.push(carry);
                            let key = Functional::Carry {
                                port,
                                chunk,
                                kind,
                                addend: digit.addend,
                            };
                            groups.add_linear(
                                key,
                                read(LinearKind::Carry {
                                    kind,
                                    addend: digit.addend,
                                }),
                                index,
                                blocks,
                                chunk,
                            )?;
                        }
                    }
                }
                if let Some(digit) = address.and_then(|address| address.digits().get(chunk)) {
                    for (delta, read_index) in [(false, digit.word), (true, digit.word_delta)] {
                        if read_index.is_some() {
                            let key = Functional::Address { port, chunk, delta };
                            let linear = read(LinearKind::Address {
                                addend: digit.addend,
                                delta,
                            });
                            groups.add_linear(key, linear, index, blocks, chunk)?;
                        }
                    }
                }
                if port == 0 && chunk == 0 && self.lowering.straddle_family().is_some() {
                    let key = Functional::Straddle(StraddleRead::Base);
                    let range = self.padding_blocks(key, &runs, &mut groups.blocks)?;
                    groups.add(key, range);
                }
                if !base.needs_mirror(descriptor) {
                    continue;
                }
                if direct.is_none() {
                    groups.add_linear(
                        Functional::Direct { port, chunk },
                        read(LinearKind::Plain { mirrored: false }),
                        index,
                        blocks,
                        chunk,
                    )?;
                }
                groups.add_linear(
                    Functional::Mirror { port, chunk },
                    read(LinearKind::Plain { mirrored: true }),
                    index,
                    blocks,
                    chunk,
                )?;
            }
        }
        // Plain cycle reads can alias only at index zero (affine binary digits).
        let mut cycle = vec![[None; 1]; self.cycle.chunks().len()];
        let core_cycles = [
            Some(CyclePoint::Read),
            self.lowering.writes().then_some(CyclePoint::Value),
            (reads.linked
                && matches!(self.selector, Selector::Tiles(_))
                && self.lowering.straddle_family().is_none())
            .then_some(CyclePoint::Link),
        ]
        .into_iter()
        .flatten()
        .flat_map(|point| {
            (0..self.cycle.chunks().len()).map(move |chunk| Functional::Cycle { point, chunk })
        });
        for key in core_cycles.chain(self.straddle_functionals()) {
            let chunk = if let Functional::Cycle { chunk, .. } = key {
                Some((chunk, false))
            } else if let Functional::Straddle(read) = key {
                read.chunk().map(|(_, chunk, mirrored)| (chunk, mirrored))
            } else {
                None
            };
            if let Some((chunk, mirrored)) = chunk {
                let descriptor = self.cycle.chunks().get(chunk).ok_or(missing.clone())?;
                let index = cycle.get_mut(chunk).ok_or(missing.clone())?;
                let linear = linear(
                    descriptor,
                    self.cycle.is_affine(),
                    1,
                    LinearKind::Plain { mirrored },
                );
                groups.add_linear(key, linear, index, &runs.cycle, chunk)?;
            } else {
                let range = self.padding_blocks(key, &runs, &mut groups.blocks)?;
                groups.add(key, range);
            }
        }
        for port in 0..self.bases.len() {
            let key = Functional::Padding { port };
            let range = self.padding_blocks(key, &runs, &mut groups.blocks)?;
            if !range.is_empty() {
                groups.add(key, range);
            }
        }
        Ok(groups)
    }

    /// The committed word forms of `PortWrite`, by first use
    /// over flavours in flag order and then ports.
    pub(super) fn word_functionals(&self) -> Vec<WordForm> {
        let mut forms = Vec::new();
        for (_, port, lowering) in self.lowering.active() {
            for form in lowering.increment_forms(port) {
                if !forms.contains(&form) {
                    forms.push(form);
                }
            }
        }
        forms
    }

    /// Every sent field with its segment reads at `lane`.
    /// `reads` must be compiled at `lane`.
    pub fn endpoint(
        &self,
        reads: &PortReads,
        points: &PortPoints,
        lane: &[F128],
    ) -> Result<Vec<EndpointField>, PortError> {
        self.endpoint_fields(reads, None, Some((&points.r_bit, lane)))
    }

    /// Every sent field with its segment reads, reusing the bit and lane
    /// equality tables already compiled into `reads`.
    pub fn endpoint_from_reads(&self, reads: &PortReads) -> Result<Vec<EndpointField>, PortError> {
        self.endpoint_fields(reads, None, None)
    }

    pub(super) fn endpoint_with_groups(
        &self,
        reads: &PortReads,
        admitted: Option<&EndpointPlan>,
    ) -> Result<Vec<EndpointField>, PortError> {
        self.endpoint_fields(reads, admitted, None)
    }

    fn endpoint_fields(
        &self,
        reads: &PortReads,
        admitted: Option<&EndpointPlan>,
        supplied: Option<(&[F128], &[F128])>,
    ) -> Result<Vec<EndpointField>, PortError> {
        // The standalone batch can supply r_3 independently of its schedule.
        let rebuilt;
        let groups =
            if let Some(groups) = admitted.filter(|groups| groups.linked() == reads.linked()) {
                groups
            } else {
                rebuilt = self.grouped(&reads.plan)?;
                &rebuilt
            };
        let mut word_tables = None;
        groups
            .fields()
            .map(|group| {
                let (pieces, constant) = if let Functional::Word(form) = *group.first {
                    let missing = PortError::Geometry("a bit point of six coordinates");
                    if let Some((bit, lane)) = supplied {
                        if word_tables.is_none() {
                            if bit.len() != 6 {
                                return Err(missing);
                            }
                            word_tables = Some((
                                Arc::new(equality_table(bit)?),
                                Arc::new(equality_table(lane)?),
                            ));
                        }
                        let (bits, lanes) = word_tables.as_ref().ok_or(missing)?;
                        self.word_reads(form, bits, lanes)?
                    } else {
                        self.word_reads(form, reads.bits.as_ref().ok_or(missing)?, &reads.lanes)?
                    }
                } else {
                    self.segment_reads_with(reads, *group.first, group.blocks, false)?
                };
                let mut functionals = vec![(*group.first, constant)];
                for &key in group.aliases {
                    let aux = reads.read(self, key)?;
                    functionals.push((key, aux.map_or(F128::zero(), |aux| aux.constant())));
                }
                Ok(EndpointField {
                    reads: pieces,
                    functionals,
                    deferred: None,
                })
            })
            .collect()
    }

    /// Verifier fast path: computes functional values directly from `reads`
    /// without materializing per-field `SegmentRead` vectors.
    pub(super) fn endpoint_values_for_verifier(
        &self,
        reads: PortReads,
        admitted: &Arc<EndpointPlan>,
        sent: &[F128],
    ) -> Result<(DeferredEnd, Vec<F128>), PortError> {
        let groups = if admitted.linked() == reads.linked() {
            Arc::clone(admitted)
        } else {
            Arc::new(self.grouped(&reads.plan)?)
        };
        if groups.len() != sent.len() {
            return Err(PortError::Geometry("one sent value per endpoint field"));
        }
        let mut values = Vec::with_capacity(groups.len() + groups.aliases.len());
        for (group, &sent_value) in groups.fields().zip(sent) {
            let constant = reads.constant(self, *group.first)?;
            values.push(sent_value + constant);
            for &key in group.aliases {
                let constant = reads.constant(self, key)?;
                values.push(sent_value + constant);
            }
        }
        let deferred = DeferredEnd(Arc::new(DeferredPortEnd { reads, groups }));
        Ok((deferred, values))
    }

    pub(super) fn word_reads(
        &self,
        form: WordForm,
        bits: &Arc<Vec<F128>>,
        lane_weights: &Arc<Vec<F128>>,
    ) -> Result<(Vec<SegmentRead>, F128), PortError> {
        let outside = PortError::Geometry("a word form outside its segments");
        let mut reads = Vec::new();
        for (segment, words) in self.segments.word_pieces(form)? {
            let len = 1 << segment.lane_bits;
            let shifts = |first| words.start - first..words.end - first;
            let lanes = if words.start == segment.first_lane
                && words.start == form.first
                && words.len() == len
                && len == lane_weights.len()
            {
                Arc::clone(lane_weights)
            } else {
                let mut lanes = vec![F128::zero(); len];
                lanes
                    .get_mut(shifts(segment.first_lane))
                    .ok_or(outside.clone())?
                    .copy_from_slice(
                        lane_weights
                            .get(shifts(form.first))
                            .ok_or(outside.clone())?,
                    );
                Arc::new(lanes)
            };
            reads.push(SegmentRead {
                segment: segment.segment,
                weights: SegmentWeights::Words {
                    bits: Arc::clone(bits),
                    lanes,
                },
            });
        }
        Ok((reads, F128::zero()))
    }

    /// A non-word functional's segment reads and its public constant.
    pub(super) fn segment_reads_with(
        &self,
        reads: &PortReads,
        key: Functional,
        blocks: &[PointerSegment],
        allow_sparse: bool,
    ) -> Result<(Vec<SegmentRead>, F128), PortError> {
        let read = |segment, weights| SegmentRead { segment, weights };
        match key {
            Functional::Word(_) => Err(PortError::Geometry("word reads need bit and lane weights")),
            Functional::Flag(flavour) => {
                let segment = self
                    .segments
                    .flags
                    .ok_or(PortError::Geometry("a flag family needs a flag segment"))?;
                let mut weights =
                    vec![F128::zero(); self.lowering.flavours().len().next_power_of_two()];
                *weights
                    .get_mut(flavour)
                    .ok_or(PortError::Geometry("a flag outside the flavours"))? = F128::from_raw(1);
                Ok((
                    vec![read(segment, SegmentWeights::Columns(weights))],
                    F128::zero(),
                ))
            }
            Functional::Head { .. }
            | Functional::Carry { .. }
            | Functional::Address { .. }
            | Functional::Direct { .. }
            | Functional::Mirror { .. }
            | Functional::Cycle { .. }
            | Functional::Straddle(_)
            | Functional::Padding { .. } => {
                let aux = reads
                    .read(self, key)?
                    .ok_or(PortError::Geometry("a pointer functional without a read"))?;
                let (layout, segments) = self.pointer(key)?;
                let mut pieces = Vec::with_capacity(blocks.len());
                for block in blocks {
                    let weights = segments.block_weights_with(layout, block, &aux, allow_sparse)?;
                    pieces.push(read(block.segment, weights));
                }
                Ok((pieces, aux.constant()))
            }
        }
    }

    /// Every block of a padding read, in segment order.
    fn padding_blocks(
        &self,
        key: Functional,
        runs: &PointerRuns<'_>,
        blocks: &mut Vec<PointerSegment>,
    ) -> Result<Range<usize>, PortError> {
        let outside = || PortError::Geometry("a pointer functional outside the layout");
        let pointer = key.pointer().ok_or_else(outside)?;
        let first = blocks.len();
        let run = runs.of(pointer)?;
        let segments = &run.segments;
        match key {
            Functional::Padding { port } => {
                if let Padding::Packed(range) = &run.padding {
                    return Ok(range.clone());
                }
                if let Padding::Selected(padding) = &run.padding {
                    blocks.extend(
                        segments
                            .iter()
                            .zip(padding)
                            .filter(|&(_, &keep)| keep)
                            .map(|(block, _)| block.clone()),
                    );
                } else {
                    let padding = self.padding_segments(port);
                    blocks.extend(
                        segments
                            .iter()
                            .filter(|block| padding.contains(&block.segment))
                            .cloned(),
                    );
                }
            }
            Functional::Straddle(StraddleRead::Padding | StraddleRead::Base) => {
                if let Padding::Packed(range) = &run.padding {
                    return Ok(range.clone());
                }
                blocks.extend_from_slice(segments);
            }
            Functional::Word(_)
            | Functional::Flag(_)
            | Functional::Head { .. }
            | Functional::Carry { .. }
            | Functional::Address { .. }
            | Functional::Direct { .. }
            | Functional::Mirror { .. }
            | Functional::Cycle { .. }
            | Functional::Straddle(_) => return Err(outside()),
        }
        Ok(first..blocks.len())
    }

    /// The layout and committed coordinates of the pointer a functional reads.
    pub(super) fn pointer(
        &self,
        key: Functional,
    ) -> Result<(&PointerLayout, &PointerSegments), PortError> {
        let missing = PortError::Geometry("a pointer functional outside the layout");
        match key.pointer().ok_or(missing.clone())? {
            Pointer::Cycle => Ok((&self.cycle, &self.segments.cycle)),
            Pointer::Base(port) => {
                let layout = self.bases.get(port).ok_or(missing.clone())?;
                Ok((layout, self.segments.bases.get(port).ok_or(missing)?))
            }
        }
    }
}

enum Padding {
    Packed(Range<usize>),
    Selected(Vec<bool>),
    BySegment,
}

/// The committed segments intersecting each digit, ordered by segment.
struct BlockRuns<'a> {
    segments: Cow<'a, [PointerSegment]>,
    padding: Padding,
    column_order: bool,
    chunks: Vec<Range<usize>>,
    overlaps: Vec<Range<usize>>,
    start: usize,
}

impl<'a> BlockRuns<'a> {
    fn new(
        layout: &PointerLayout,
        geometry: &'a PointerSegments,
        blocks: &mut Vec<PointerSegment>,
    ) -> Self {
        let mut segments = Cow::Borrowed(geometry.blocks.as_slice());
        let segment_order = segments
            .windows(2)
            .all(|pair| matches!(pair, [left, right] if left.segment < right.segment));
        if !segment_order {
            segments.to_mut().sort_by_key(|block| block.segment);
        } else if let Some(first) = geometry.packed_start(layout) {
            let start = blocks.len();
            blocks.extend_from_slice(&segments);
            let column = layout.flag_columns().end;
            let overlaps = segments
                .iter()
                .map(|block| {
                    let run = &block.columns;
                    column + (run.start - first)..column + (run.end - first)
                })
                .collect::<Vec<_>>();
            // Every support lies within its digit. Adjacent digits can share
            // the same unsplit boundary block without clipping it twice.
            let mut next = 0;
            let mut chunks = Vec::with_capacity(layout.chunks().len());
            for chunk in layout.chunks() {
                let begin = next;
                while overlaps
                    .get(next)
                    .is_some_and(|run| run.end <= chunk.columns.end)
                {
                    next += 1;
                }
                let shared = overlaps
                    .get(next)
                    .is_some_and(|run| run.start < chunk.columns.end);
                chunks.push(begin..next + usize::from(shared));
            }
            return Self {
                segments,
                padding: Padding::Packed(start..blocks.len()),
                column_order: true,
                chunks,
                overlaps,
                start,
            };
        }
        let column_order = segments
            .windows(2)
            .all(|pair| matches!(pair, [left, right] if left.columns.end <= right.columns.start));
        // A repeated segment number selects all blocks with that number for
        // padding. Distinct segments can be recorded during the overlap scan.
        let mut padding = (segment_order && column_order).then(|| vec![false; segments.len()]);
        let mut chunks = Vec::with_capacity(layout.chunks().len());
        let mut overlaps = Vec::with_capacity(layout.chunks().len() + geometry.blocks.len());
        let start = blocks.len();
        for (committed, chunk) in geometry.chunks.iter().zip(layout.chunks()) {
            let first = overlaps.len();
            let first_block = if column_order {
                segments.partition_point(|block| block.columns.end <= committed.start)
            } else {
                0
            };
            let candidates = segments.get(first_block..).unwrap_or_default();
            for (i, block) in candidates.iter().enumerate() {
                if column_order && block.columns.start >= committed.end {
                    break;
                }
                let start = committed.start.max(block.columns.start);
                let end = committed.end.min(block.columns.end);
                if start < end {
                    if let Some(covered) = padding
                        .as_mut()
                        .and_then(|padding| padding.get_mut(first_block + i))
                    {
                        *covered |= layout.is_affine() || start == committed.start;
                    }
                    let start = chunk.columns.start + (start - committed.start);
                    let end = chunk.columns.start + (end - committed.start);
                    overlaps.push(start..end);
                    blocks.push(block.clone());
                }
            }
            chunks.push(first..overlaps.len());
        }
        Self {
            segments,
            padding: padding.map_or(Padding::BySegment, Padding::Selected),
            column_order,
            chunks,
            overlaps,
            start,
        }
    }

    fn block_range(
        &self,
        support: &Support<'_>,
        chunk: usize,
        out: &mut Vec<PointerSegment>,
    ) -> Result<Range<usize>, PortError> {
        let chunk = self.chunks.get(chunk).ok_or(PortError::Geometry(
            "a pointer functional outside the layout",
        ))?;
        let range = self.start + chunk.start..self.start + chunk.end;
        if chunk.len() <= 1 {
            return Ok(range);
        }
        let overlaps = self.overlaps.get(chunk.clone()).unwrap_or_default();
        if self.column_order {
            if let Support::Interval(support) = support {
                let first = if overlaps.first().is_some_and(|run| run.end > support.start) {
                    0
                } else {
                    overlaps.partition_point(|run| run.end <= support.start)
                };
                let last = if overlaps.last().is_some_and(|run| run.start < support.end) {
                    overlaps.len()
                } else {
                    overlaps.partition_point(|run| run.start < support.end)
                };
                return Ok(range.start + first..range.start + last);
            }
        }
        let mut selected = overlaps
            .iter()
            .zip(range)
            .filter_map(|(run, index)| support.hits(run).then_some(index));
        let Some(first) = selected.next() else {
            return Ok(0..0);
        };
        let mut end = first + 1;
        for index in selected.by_ref() {
            if index != end {
                let start = out.len();
                out.extend_from_within(first..end);
                for index in std::iter::once(index).chain(selected) {
                    if let Some(block) = out.get(index).cloned() {
                        out.push(block);
                    }
                }
                return Ok(start..out.len());
            }
            end += 1;
        }
        Ok(first..end)
    }
}

/// The block runs of a family's cycle pointer and of each base pointer.
struct PointerRuns<'a> {
    cycle: BlockRuns<'a>,
    bases: Vec<BlockRuns<'a>>,
}

impl<'a> PointerRuns<'a> {
    fn new(family: &'a PortFamily, blocks: &mut Vec<PointerSegment>) -> Self {
        let cycle = BlockRuns::new(&family.cycle, &family.segments.cycle, blocks);
        let bases = (family.bases.iter().zip(&family.segments.bases))
            .map(|(layout, segments)| BlockRuns::new(layout, segments, blocks))
            .collect();
        Self { cycle, bases }
    }

    fn of(&self, pointer: Pointer) -> Result<&BlockRuns<'a>, PortError> {
        let missing = || PortError::Geometry("a pointer functional outside the layout");
        match pointer {
            Pointer::Cycle => Ok(&self.cycle),
            Pointer::Base(port) => self.bases.get(port).ok_or_else(missing),
        }
    }
}
