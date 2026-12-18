//! The record table's segments, their allocator exponents and the
//! cell of every committed bit.

use super::record::KeccakPortRecord;
use super::KeccakPortError;
use crate::stages::link::binary::descriptor::KeccakRecordShape;
use crate::stages::link::pointer::PointerLayout;
use crate::stages::reduce::ports::{PointerSegment, PointerSegments, WordSegment};
use binary_jolt_arith::family::capacity;
use binary_jolt_arith::family::pointer::Pointer;
use binary_jolt_arith::keccak::{KeccakNative, KeccakPartition};
use binary_jolt_arith::Layout;
use std::num::NonZeroU32;
use std::ops::Range;

const WORD_BITS: u32 = u64::BITS.ilog2();
const FLAG_BITS: u32 = 1;
const CHECKPOINT_LANES: usize = 25;

/// The logical descriptor entries of a Keccak record
/// (`docs/book/src/04-families.md`, "Xkeccak"). `KeccakSegment::ALL` fixes
/// their order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeccakSegment {
    /// `S_12`, the state after twelve rounds.
    S12,
    Cycle,
    /// The base of port `π`, in rs1, rs2, rd order.
    Base(usize),
    Flags,
    Increment,
}

impl KeccakSegment {
    pub const ALL: [Self; 7] = [
        Self::S12,
        Self::Cycle,
        Self::Base(0),
        Self::Base(1),
        Self::Base(2),
        Self::Flags,
        Self::Increment,
    ];

    pub(crate) const fn packed_read(self) -> bool {
        matches!(self, Self::S12 | Self::Increment)
    }

    pub const fn index(self) -> Option<usize> {
        match self {
            Self::S12 => Some(0),
            Self::Cycle => Some(1),
            Self::Base(port) if port < 3 => Some(2 + port),
            Self::Base(_) => None,
            Self::Flags => Some(5),
            Self::Increment => Some(6),
        }
    }
}

/// One aligned span of a pointer's packed cells, `offset .. offset + 2^log_width`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CellSpan {
    offset: usize,
    log_width: u32,
}

fn spans(cells: usize) -> impl Iterator<Item = CellSpan> {
    let mut next = 0;
    capacity::spans(cells as u64).map(move |log_width| {
        let offset = next;
        next += 1 << log_width;
        CellSpan { offset, log_width }
    })
}

/// An affine pointer's packed cells: its chunk widths, low chunk first, its
/// verifier layout and the aligned spans of its cells, widest first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PackedPointer {
    widths: Vec<u32>,
    layout: PointerLayout,
    spans: Vec<CellSpan>,
}

/// Each chunk's packed cells: its committed column range, shifted so the
/// first chunk starts at cell 0. `PointerLayout::affine_digits` lays the
/// chunks out contiguously in ascending order, so no shift underflows.
fn packed_chunks(layout: &PointerLayout) -> impl Iterator<Item = Range<usize>> + '_ {
    let first = layout
        .chunks()
        .first()
        .map_or(0, |chunk| chunk.columns.start);
    (layout.chunks().iter())
        .map(move |chunk| chunk.columns.start - first..chunk.columns.end - first)
}

impl PackedPointer {
    /// `PointerLayout::affine_digits` admits only widths in
    /// `1..=MAX_CHUNK_BITS` summing below `usize::BITS`, which bounds every
    /// shift below.
    fn new(widths: Vec<u32>) -> Result<Self, KeccakPortError> {
        let layout = PointerLayout::affine_digits(widths.iter().map(|&width| width as usize))?;
        let cells = packed_chunks(&layout).last().map_or(0, |chunk| chunk.end);
        let spans = spans(cells).collect();
        Ok(Self {
            widths,
            layout,
            spans,
        })
    }

    /// The packed cells of `value`'s nonzero digits, low chunk first, or
    /// `None` when `value` has bits past the pointer.
    pub(super) fn block_count(&self) -> usize {
        self.spans.len()
    }

    pub(super) fn contains(&self, value: usize) -> bool {
        u32::try_from(self.layout.bits())
            .ok()
            .and_then(|bits| value.checked_shr(bits))
            == Some(0)
    }

    pub(super) fn cells(&self, value: usize) -> Option<impl Iterator<Item = usize> + '_> {
        self.contains(value).then(|| {
            let mut rest = value;
            (self.widths.iter().zip(packed_chunks(&self.layout))).filter_map(
                move |(&width, chunk)| {
                    let digit = rest & ((1 << width) - 1);
                    rest >>= width;
                    digit.checked_sub(1).map(|index| chunk.start + index)
                },
            )
        })
    }

    /// The committed coordinates of PR14: each chunk's packed range and one
    /// block per span, numbered from `first`.
    pub(super) fn segments(&self, first: usize) -> PointerSegments {
        PointerSegments {
            chunks: packed_chunks(&self.layout).collect(),
            blocks: (first..)
                .zip(&self.spans)
                .map(|(segment, span)| PointerSegment {
                    segment,
                    columns: span.offset..span.offset + (1 << span.log_width),
                })
                .collect(),
        }
    }
}

/// The committed Keccak records, their cycle pointer, the
/// bases' shared layout, and each logical entry's first column span.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeccakPortShape {
    partition: KeccakPartition,
    capacity: u64,
    cycle_pointer: Pointer,
    pub(super) cycle: PackedPointer,
    pub(super) base: PackedPointer,
    /// The first PR14 segment of each logical entry, by logical index.
    first: [usize; KeccakSegment::ALL.len()],
    ports: usize,
    written: usize,
}

impl KeccakPortShape {
    /// A full native batch for a standalone partition. Use [`Self::with_capacity`]
    /// for a declared local table, which can be smaller than the native batch.
    pub fn new(
        partition: KeccakPartition,
        calls: usize,
        log_T: usize,
        layout: &Layout,
    ) -> Result<Option<Self>, KeccakPortError> {
        if calls == 0 {
            return Ok(None);
        }
        let batch = Self::single_partition(partition, (calls - 1).bit_width() as u8)
            .ok_or(KeccakPortError::Calls { calls })?;
        Self::with_records(partition, usize::from(batch.n()), log_T, layout).map(Some)
    }

    /// The declared capacity excludes the public suffix of the local cube.
    pub fn with_capacity(
        partition: KeccakPartition,
        capacity: NonZeroU32,
        log_T: usize,
        layout: &Layout,
    ) -> Result<Self, KeccakPortError> {
        Self::for_height(partition, u64::from(capacity.get()), log_T, layout)
    }

    pub(crate) fn for_height(
        partition: KeccakPartition,
        capacity: u64,
        log_T: usize,
        layout: &Layout,
    ) -> Result<Self, KeccakPortError> {
        let log_t =
            u32::try_from(log_T).map_err(|_| KeccakPortError::TraceExponent { exponent: log_T })?;
        let cycle_pointer = Pointer::balanced(log_t, log_t.div_ceil(5))?;
        let cycle = PackedPointer::new(cycle_pointer.widths().to_vec())?;
        let base = PackedPointer::new(ram_widths(layout).collect())?;
        Self::for_height_with_pointers(partition, capacity, cycle_pointer, cycle, base)
    }

    pub(crate) fn cycle_for_trace(
        log_T: usize,
    ) -> Result<(Pointer, PackedPointer), KeccakPortError> {
        let log_t =
            u32::try_from(log_T).map_err(|_| KeccakPortError::TraceExponent { exponent: log_T })?;
        let cycle_pointer = Pointer::balanced(log_t, log_t.div_ceil(5))?;
        let cycle = PackedPointer::new(cycle_pointer.widths().to_vec())?;
        Ok((cycle_pointer, cycle))
    }

    pub(crate) fn base_for_layout(layout: &Layout) -> Result<PackedPointer, KeccakPortError> {
        PackedPointer::new(ram_widths(layout).collect())
    }

    pub(crate) fn for_height_with_pointers(
        partition: KeccakPartition,
        capacity: u64,
        cycle_pointer: Pointer,
        cycle: PackedPointer,
        base: PackedPointer,
    ) -> Result<Self, KeccakPortError> {
        let records = capacity
            .checked_sub(1)
            .ok_or(KeccakPortError::Calls { calls: 0 })?
            .bit_width() as usize;
        if records > KeccakRecordShape::MAX_RECORDS {
            return Err(KeccakPortError::RecordExponent { records });
        }
        Ok(Self::from_pointers(
            partition,
            capacity,
            cycle_pointer,
            cycle,
            base,
        ))
    }

    /// A full local cube, including the singleton at exponent zero.
    pub fn with_records(
        partition: KeccakPartition,
        records: usize,
        log_T: usize,
        layout: &Layout,
    ) -> Result<Self, KeccakPortError> {
        Self::with_ram_widths(partition, records, log_T, ram_widths(layout).collect())
    }

    pub(crate) fn with_ram_widths(
        partition: KeccakPartition,
        records: usize,
        log_T: usize,
        ram_widths: Vec<u32>,
    ) -> Result<Self, KeccakPortError> {
        if records > KeccakRecordShape::MAX_RECORDS {
            return Err(KeccakPortError::RecordExponent { records });
        }
        Self::build(partition, 1u64 << records, log_T, ram_widths)
    }

    fn build(
        partition: KeccakPartition,
        capacity: u64,
        log_T: usize,
        ram_widths: Vec<u32>,
    ) -> Result<Self, KeccakPortError> {
        let (cycle_pointer, cycle) = Self::cycle_for_trace(log_T)?;
        let base = PackedPointer::new(ram_widths)?;
        Ok(Self::from_pointers(
            partition,
            capacity,
            cycle_pointer,
            cycle,
            base,
        ))
    }

    fn from_pointers(
        partition: KeccakPartition,
        capacity: u64,
        cycle_pointer: Pointer,
        cycle: PackedPointer,
        base: PackedPointer,
    ) -> Self {
        let ports = partition.ports().count();
        let written = partition.writer().map_or(0, |(_, abi)| abi.words);
        let mut shape = Self {
            partition,
            capacity,
            cycle_pointer,
            cycle,
            base,
            first: [0; KeccakSegment::ALL.len()],
            ports,
            written,
        };
        let mut next = 0;
        shape.first = KeccakSegment::ALL.map(|segment| {
            let first = next;
            next += match segment {
                KeccakSegment::S12 | KeccakSegment::Increment => {
                    shape.lanes(segment).count_ones() as usize
                }
                KeccakSegment::Flags => 1,
                KeccakSegment::Cycle | KeccakSegment::Base(_) => {
                    shape.pointer(segment).map_or(0, |p| p.spans.len())
                }
            };
            first
        });
        shape
    }

    pub fn segments(&self) -> impl Iterator<Item = KeccakSegment> + '_ {
        KeccakSegment::ALL
            .into_iter()
            .filter(|&segment| self.has(segment))
    }

    fn has(&self, segment: KeccakSegment) -> bool {
        !matches!(segment, KeccakSegment::Base(port) if port >= self.ports)
    }

    fn lanes(&self, segment: KeccakSegment) -> usize {
        match segment {
            KeccakSegment::S12 => CHECKPOINT_LANES,
            KeccakSegment::Increment => self.written,
            KeccakSegment::Cycle | KeccakSegment::Base(_) | KeccakSegment::Flags => 0,
        }
    }

    pub fn word_segments(&self, segment: KeccakSegment) -> impl Iterator<Item = WordSegment> {
        let lanes = self.lanes(segment);
        self.first_segment(segment)
            .into_iter()
            .flat_map(move |first| {
                (first..)
                    .zip(spans(lanes))
                    .map(|(segment, span)| WordSegment {
                        segment,
                        first_lane: span.offset,
                        lane_bits: span.log_width as usize,
                    })
            })
    }

    pub fn pointer_segments(&self, segment: KeccakSegment) -> Option<PointerSegments> {
        Some(
            self.pointer(segment)?
                .segments(self.first_segment(segment)?),
        )
    }

    pub fn pointer_widths(&self, segment: KeccakSegment) -> Option<&[u32]> {
        Some(&self.pointer(segment)?.widths)
    }

    /// Allocator entry index for logical column span `column_segment` and
    /// capacity rank span `rank_span`.
    pub fn rect_index(&self, column_segment: usize, rank_span: usize) -> usize {
        column_segment * self.capacity.count_ones() as usize + rank_span
    }

    /// Checks that `data` has no out-of-range pointer or unused-lane bits.
    pub fn validate_record(
        &self,
        record: u64,
        data: &KeccakPortRecord,
    ) -> Result<(), KeccakPortError> {
        if record >= self.capacity
            || data
                .s12
                .iter()
                .skip(CHECKPOINT_LANES)
                .any(|&word| word != 0)
            || data
                .increment
                .iter()
                .skip(self.written)
                .any(|&word| word != 0)
        {
            return Err(KeccakPortError::Cell { record });
        }
        if !self.cycle.contains(data.cycle) {
            return Err(KeccakPortError::Cycle { cycle: data.cycle });
        }
        for (port, &base) in data.bases.iter().enumerate() {
            if !self.base.contains(base) {
                return Err(KeccakPortError::Base { port });
            }
            if port >= self.ports && base != 0 {
                return Err(KeccakPortError::Cell { record });
            }
        }
        Ok(())
    }

    /// `m_K`.
    pub fn record_bits(&self) -> usize {
        (self.capacity - 1).bit_width() as usize
    }

    pub fn capacity(&self) -> u64 {
        self.capacity
    }

    /// Native geometry when this is the only occupied partition.
    pub fn native_batch(&self) -> Option<KeccakNative> {
        Self::single_partition(self.partition, self.record_bits() as u8)
    }

    fn single_partition(partition: KeccakPartition, log: u8) -> Option<KeccakNative> {
        KeccakNative::from_local_logs(KeccakPartition::ALL.map(|p| (p == partition).then_some(log)))
    }

    pub fn partition(&self) -> KeccakPartition {
        self.partition
    }

    pub fn cycle_pointer(&self) -> &Pointer {
        &self.cycle_pointer
    }

    /// Each base's chunk widths, low chunk first: the RAM layout's read-address chunks.
    pub fn base_widths(&self) -> &[u32] {
        &self.base.widths
    }

    pub fn cycle_layout(&self) -> &PointerLayout {
        &self.cycle.layout
    }

    pub fn base_layout(&self) -> &PointerLayout {
        &self.base.layout
    }

    /// The padding record, shared by every unused record.
    pub fn dead(&self) -> &KeccakPortRecord {
        static DEAD: KeccakPortRecord = KeccakPortRecord::dead();
        &DEAD
    }

    pub(super) fn pointer(&self, segment: KeccakSegment) -> Option<&PackedPointer> {
        match segment {
            KeccakSegment::Cycle => Some(&self.cycle),
            KeccakSegment::Base(port) if port < self.ports => Some(&self.base),
            KeccakSegment::S12
            | KeccakSegment::Base(_)
            | KeccakSegment::Flags
            | KeccakSegment::Increment => None,
        }
    }

    /// The PR14 segment number of the entry's first (widest) span.
    pub fn first_segment(&self, segment: KeccakSegment) -> Option<usize> {
        self.has(segment).then_some(())?;
        self.first.get(segment.index()?).copied()
    }

    /// Column spans first, then the allocated rank spans of each column span.
    pub fn segment_exponents(&self, segment: KeccakSegment) -> Vec<u32> {
        let mut exponents = Vec::new();
        self.append_exponents(segment, &mut exponents);
        exponents
    }

    fn append_exponents(&self, segment: KeccakSegment, out: &mut Vec<u32>) {
        let mut append = |width| out.extend(capacity::spans(self.capacity).map(|log| width + log));
        match segment {
            KeccakSegment::S12 | KeccakSegment::Increment => {
                for piece in self.word_segments(segment) {
                    append(WORD_BITS + piece.lane_bits as u32);
                }
            }
            KeccakSegment::Flags => append(FLAG_BITS),
            KeccakSegment::Cycle | KeccakSegment::Base(_) => {
                if let Some(pointer) = self.pointer(segment) {
                    for span in &pointer.spans {
                        append(span.log_width);
                    }
                }
            }
        }
    }

    pub fn exponents(&self) -> Vec<u32> {
        let mut exponents = Vec::new();
        for segment in self.segments() {
            self.append_exponents(segment, &mut exponents);
        }
        exponents
    }

    fn rank(&self, record: u64) -> Option<(usize, u64)> {
        if record >= self.capacity {
            return None;
        }
        // The highest differing bit is the span size. Higher set bits precede it.
        let log = (record ^ self.capacity).ilog2();
        Some((
            (self.capacity >> (log + 1)).count_ones() as usize,
            record & ((1 << log) - 1),
        ))
    }

    /// The PR14 segment and local index of record `record`'s local cell
    /// `local` of `segment`, low coordinates first: `z + 64ℓ` in a view or the
    /// increment, `f` in the flag group, and a pointer's packed cell `o` in its
    /// span `[s, s + 2^k)` as `o − s`. The record coordinates follow.
    pub fn cell(&self, record: u64, segment: KeccakSegment, local: usize) -> Option<(usize, u64)> {
        self.piece_cell(self.rank(record)?, segment, local)
    }

    fn piece_cell(
        &self,
        (span, record): (usize, u64),
        segment: KeccakSegment,
        local: usize,
    ) -> Option<(usize, u64)> {
        let index = |column| self.rect_index(column, span);
        let first = self.first_segment(segment)?;
        let fixed = |bits: u32| {
            (local >> bits == 0).then(|| (index(first), local as u64 + (record << bits)))
        };
        match segment {
            KeccakSegment::S12 | KeccakSegment::Increment => {
                self.word_segments(segment).find_map(|piece| {
                    let offset = local.checked_sub(piece.first_lane << WORD_BITS)?;
                    let bits = WORD_BITS + piece.lane_bits as u32;
                    (offset >> bits == 0)
                        .then(|| (index(piece.segment), offset as u64 + (record << bits)))
                })
            }
            KeccakSegment::Flags => fixed(FLAG_BITS),
            KeccakSegment::Cycle | KeccakSegment::Base(_) => {
                let pointer = self.pointer(segment)?;
                (first..).zip(&pointer.spans).find_map(|(segment, span)| {
                    let offset = local.checked_sub(span.offset)?;
                    (offset >> span.log_width == 0)
                        .then(|| (index(segment), offset as u64 + (record << span.log_width)))
                })
            }
        }
    }

    /// Visits every set cell of record `record` holding `data`.
    pub fn visit_cells(
        &self,
        record: u64,
        data: &KeccakPortRecord,
        mut visit: impl FnMut((usize, u64)) -> Result<(), KeccakPortError>,
    ) -> Result<(), KeccakPortError> {
        let rank = self.rank(record).ok_or(KeccakPortError::Cell { record })?;
        let mut set = |segment, local| {
            visit(
                self.piece_cell(rank, segment, local)
                    .ok_or(KeccakPortError::Cell { record })?,
            )
        };
        let views = [
            (KeccakSegment::S12, &data.s12[..]),
            (KeccakSegment::Increment, &data.increment[..]),
        ];
        for (segment, words) in views {
            for (lane, &word) in words.iter().enumerate() {
                let mut rest = word;
                while rest != 0 {
                    set(segment, 64 * lane + rest.trailing_zeros() as usize)?;
                    rest &= rest - 1;
                }
            }
        }
        for (flag, _) in data.flags.iter().enumerate().filter(|(_, &set)| set) {
            set(KeccakSegment::Flags, flag)?;
        }
        let cycle = data.cycle;
        for cell in (self.cycle.cells(cycle)).ok_or(KeccakPortError::Cycle { cycle })? {
            set(KeccakSegment::Cycle, cell)?;
        }
        for (port, &base) in data.bases.iter().enumerate() {
            for cell in (self.base.cells(base)).ok_or(KeccakPortError::Base { port })? {
                set(KeccakSegment::Base(port), cell)?;
            }
        }
        Ok(())
    }
}

/// `layout`'s RAM read-address chunk widths, low chunk first.
pub(super) fn ram_widths(layout: &Layout) -> impl Iterator<Item = u32> + '_ {
    (layout.ram_ra().iter()).map(|chunk| u32::from(chunk.bits()))
}
