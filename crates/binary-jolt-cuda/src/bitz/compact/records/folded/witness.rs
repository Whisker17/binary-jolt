use crate::device::{ExpandedTrace, OUTER};
use binary_jolt_arith::family::pointer::packed::RecordRects;
use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::integer::placement::RecordPlacement;
use binary_jolt_arith::integer::{MOpcode, Record, UpperCells};
use binary_jolt_arith::{MAX_CHUNKS, SHEET_COLUMNS};
use binary_jolt_prover::bitz::front::IntegerSlot;
use binary_jolt_prover::plane::BinaryJoltWitness;
use binary_jolt_verifier::bitz::bridge::weights::{Omega, COMPACT_TENSOR_LOG_LIMIT, MAX_TERMS};
use binary_jolt_verifier::bitz::leaves::{LeafSource, PieceClass};
use jolt_field::F128;
use rayon::prelude::*;

use super::{
    pack_words, CompactError, FoldedRecordLayout, FoldedRecords, IntegerLayout, PayloadLayout,
    RecordError,
};
use crate::bitz::aux_reduce::records_projection::{
    NativeSheet as Gather, ProjectionArgs, SplitPlan, MAX_TILES, SPLIT_TERM_WORDS,
};
#[cfg(not(feature = "cuda"))]
use crate::device::resident_unlinked;
use std::ffi::c_void;
type Handle = *mut c_void;
type Status = i32;
#[cfg(feature = "cuda")]
use crate::device::schedule::SchedulePlan;
use crate::device::{DeviceCopy, DeviceTable, ProofContext, Shape, TableId, BITZ_FRONT};

#[derive(Clone, Copy, Default)]
#[repr(transparent)]
struct Raw([u64; 5]);

#[expect(
    unsafe_code,
    reason = "raw record transfer uses five initialized words"
)]
// SAFETY: Raw has exactly five unpadded words and accepts every bit pattern.
unsafe impl DeviceCopy for Raw {}

impl Raw {
    fn new(record: &Record, cycle: u32) -> Self {
        let flags = u64::from(record.position)
            | (u64::from(record.zero_divisor) << 8)
            | (u64::from(record.overflow) << 9)
            | (u64::from(record.keys_differ) << 10)
            | (u64::from(cycle) << 32);
        Self([record.rs1, record.rs2, record.rd, record.advice, flags])
    }
}

#[repr(C)]
struct PackArgs {
    records: u64,
    logical: u64,
    pointers: u64,
    count: u64,
    opcode: u64,
    gather: Gather,
    tile: Tile,
}

// A tile lies in one dyadic rank span for each run of record columns.
#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Cells {
    origin: u64,
    first: u64,
    log_columns: u32,
    width: u32,
}

impl Cells {
    fn new(rect: Rect, first: u64, log_width: u32) -> Self {
        Self {
            origin: rect.row * SHEET_COLUMNS as u64 + rect.column as u64,
            first: first << log_width,
            log_columns: rect.log_columns,
            width: 1 << log_width,
        }
    }
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Tile {
    advice: Cells,
    upper: Cells,
    indicators: [Cells; MAX_CHUNKS],
    widths: [u32; MAX_CHUNKS],
    chunks: u32,
    interleaved: u32,
}

impl Tile {
    fn new(
        placement: &RecordPlacement,
        (advice, indicators): &(RecordRects, RecordRects),
        first: u64,
        count: u64,
    ) -> Result<Self, CompactError> {
        let layout = placement.advice().ok_or(CompactError::Shape)?;
        let pointer = placement.pointer().ok_or(CompactError::Shape)?;
        let span = |rects: &RecordRects, offset| {
            let (span, _) = rects
                .locate(first, offset)
                .map_err(|_| CompactError::Shape)?;
            if first + count > span.records().end || span.offset != offset {
                return Err(CompactError::Shape);
            }
            Ok(Cells::new(span.rect, first - span.first, span.log_width))
        };
        let mut tile = Self {
            advice: span(advice, 0)?,
            interleaved: u32::from(layout.upper_cells() == Some(UpperCells::InWord)),
            chunks: pointer.widths().len() as u32,
            ..Self::default()
        };
        if layout.upper_cells() == Some(UpperCells::Segment) && layout.upper_rank(first).is_some() {
            let (span, local) = placement.upper_span(first).ok_or(CompactError::Shape)?;
            if local + count > span.records().end - span.first {
                return Err(CompactError::Shape);
            }
            tile.upper = Cells::new(span.rect, local, span.log_width);
        }
        tile.widths
            .get_mut(..pointer.widths().len())
            .ok_or(CompactError::Shape)?
            .copy_from_slice(pointer.widths());
        let mut offset = 0;
        for cells in &mut tile.indicators {
            if offset == pointer.committed_bits() as u64 {
                return Ok(tile);
            }
            *cells = span(indicators, offset)?;
            offset += u64::from(cells.width);
        }
        if offset != pointer.committed_bits() as u64 {
            return Err(CompactError::Shape);
        }
        Ok(tile)
    }
}

const _: () = assert!(size_of::<PackArgs>() == 512);

type PlacedClasses = (usize, Vec<(MOpcode, usize, usize)>);

impl FoldedRecordLayout {
    pub(crate) fn placed_advice(&self, trace_rows: u64) -> Result<usize, CompactError> {
        super::check_trace_domain(trace_rows)?;
        if self.staging.is_some()
            || self.native.raw_reader.is_some()
            || self.native.count as u64 > trace_rows
        {
            return Err(CompactError::Binding);
        }
        let cycles = usize::try_from(trace_rows).map_err(|_| CompactError::Overflow)?;
        cycles
            .checked_mul(size_of::<u32>())
            .and_then(|refs| refs.checked_next_multiple_of(256))
            .zip(self.rows.bytes.checked_next_multiple_of(256))
            .and_then(|(refs, payload)| refs.checked_add(payload))
            .ok_or(CompactError::Overflow)
    }

    // Stage A appends T cycle references and m advice words after the compact payload.
    pub(crate) fn placed_slab_fields(&self, trace_rows: u64) -> Result<usize, CompactError> {
        if self.native.count == 0 {
            return Ok(0);
        }
        self.placed_advice(trace_rows)?
            .checked_add(
                self.native
                    .count
                    .checked_mul(size_of::<u64>())
                    .ok_or(CompactError::Overflow)?,
            )
            .and_then(|end| end.checked_next_multiple_of(256))
            .map(|bytes| bytes / size_of::<F128>())
            .ok_or(CompactError::Overflow)
    }

    pub(crate) fn placed_classes(
        &self,
        placement: &RecordPlacement,
    ) -> Result<PlacedClasses, CompactError> {
        if self.staging.is_some()
            || placement.live() == 0
            || self.native.count as u64 != placement.live()
            || !self.layout.matches_m_counts(placement.counts())
        {
            return Err(CompactError::Binding);
        }
        let cycles = 1u64
            .checked_shl(placement.log_t())
            .ok_or(CompactError::Overflow)?;
        let advice = self.placed_advice(cycles)?;
        let classes = self
            .rows
            .classes
            .iter()
            .map(|span| (span.opcode, span.records, span.pointers.start))
            .collect();
        Ok((advice, classes))
    }
}

#[derive(Debug)]
pub(super) struct NativeLayout {
    raw_reader: Option<TableId<F128>>,
    count: usize,
    descriptors: TableId<F128>,
    factors: TableId<F128>,
    scratch: TableId<F128>,
    replies: TableId<F128>,
    capacities: [usize; 4],
}

impl NativeLayout {
    pub(super) fn declare(
        shape: &mut Shape,
        layout: &IntegerLayout,
        rows: &PayloadLayout,
        placed_pieces: Option<usize>,
    ) -> Result<Self, RecordError> {
        if placed_pieces == Some(0) {
            return Err(CompactError::Shape.into());
        }
        let count = rows.classes.iter().try_fold(0usize, |sum, span| {
            sum.checked_add(span.records).ok_or(CompactError::Overflow)
        })?;
        // Every tensor uses a bounded low table and two halves of its high equality.
        let log = layout.log_slots();
        let factors = (1usize << COMPACT_TENSOR_LOG_LIMIT)
            + (1usize << (log / 2))
            + (1usize << log.div_ceil(2));
        let capacities = [
            (MAX_TERMS * (SPLIT_TERM_WORDS + 1)).div_ceil(2),
            MAX_TERMS * factors,
            MAX_TERMS * MAX_TILES,
            // Control drains each packet. The resident writer retains every piece.
            placed_pieces.unwrap_or(MAX_TERMS),
        ];
        let mut table = |i: usize| shape.table(capacities[i], BITZ_FRONT..=BITZ_FRONT);
        let [descriptors, factors, scratch, replies] = [table(0)?, table(1)?, table(2)?, table(3)?];
        // Keep the Raw M reservation through outer even when no reader may bind it.
        let raw_reader = if count == 0 {
            None
        } else {
            let bytes = count
                .checked_mul(size_of::<Raw>())
                .ok_or(CompactError::Overflow)?;
            let id = shape.table(bytes.div_ceil(size_of::<F128>()), BITZ_FRONT..=OUTER)?;
            placed_pieces.is_none().then_some(id)
        };
        Ok(Self {
            raw_reader,
            count,
            descriptors,
            factors,
            scratch,
            replies,
            capacities,
        })
    }

    pub(super) fn bind_split(
        &self,
        ctx: &ProofContext,
    ) -> Result<[DeviceTable<F128>; 4], RecordError> {
        let [descriptors, factors, scratch, replies] = self.capacities;
        Ok([
            ctx.reserve(self.descriptors, descriptors)?,
            ctx.reserve(self.factors, factors)?,
            ctx.reserve(self.scratch, scratch)?,
            ctx.reserve(self.replies, replies)?,
        ])
    }

    pub(super) fn pack(
        &self,
        ctx: &ProofContext,
        rows: &PayloadLayout,
        witness: &BinaryJoltWitness,
        expanded: Option<&ExpandedTrace>,
        placement: &RecordPlacement,
        payload: &DeviceTable<F128>,
    ) -> Result<DeviceTable<F128>, RecordError> {
        let source = witness.integer_records().ok_or(CompactError::Shape)?;
        if source.len() != self.count
            || placement.live() != self.count as u64
            || rows.classes.iter().any(|span| {
                source.cycles(span.opcode).len() != span.records
                    || placement.counts()[span.opcode as usize] != span.records as u64
            })
        {
            return Err(CompactError::Shape.into());
        }
        let raw = ctx.reserve(
            self.raw_reader.ok_or(CompactError::Binding)?,
            (self.count * size_of::<Raw>()).div_ceil(size_of::<F128>()),
        )?;
        let resident = if let Some(trace) = expanded {
            Some((
                Gather::resident(ctx, trace, placement, 1usize << placement.log_t())?,
                placement.record_rects().ok_or(CompactError::Shape)?,
            ))
        } else {
            self.upload_host(ctx, rows, witness, 1_u64 << placement.log_t(), &raw)?;
            None
        };
        let words = expanded
            .into_iter()
            .flat_map(ExpandedTrace::words)
            .map(DeviceTable::ordered_fields)
            .collect::<Vec<_>>();
        let mut base = 0usize;
        for span in &rows.classes {
            let launch = |local: usize, count, gather, tile| {
                let args = PackArgs {
                    records: raw
                        .device()
                        .wrapping_byte_add((base + local) * size_of::<Raw>())
                        .addr() as u64,
                    logical: payload
                        .device()
                        .wrapping_byte_add(span.logical.start + local * span.stride)
                        .addr() as u64,
                    pointers: payload
                        .device()
                        .wrapping_byte_add(span.pointers.start + local * size_of::<u32>())
                        .addr() as u64,
                    count,
                    opcode: span.opcode as u64,
                    gather,
                    tile,
                };
                ctx.launch(
                    "BitZ pack records",
                    [&raw, payload].into_iter().chain(&words),
                    |stream| pack(stream, &args),
                )
            };
            if let Some((gather, rects)) = &resident {
                for tile in placement
                    .tiles()
                    .iter()
                    .filter(|tile| tile.class_id == span.opcode)
                {
                    let count = 1_u64 << tile.log_size;
                    let coords = Tile::new(placement, rects, tile.global_start, count)?;
                    launch(tile.local_start as usize, count, *gather, coords)?;
                }
            } else {
                launch(0, span.records as u64, Gather::default(), Tile::default())?;
            }
            base += span.records;
        }
        Ok(raw.into_read_only())
    }

    fn upload_host(
        &self,
        ctx: &ProofContext,
        rows: &PayloadLayout,
        witness: &BinaryJoltWitness,
        trace_rows: u64,
        raw: &DeviceTable<F128>,
    ) -> Result<(), RecordError> {
        let source = witness.integer_records().ok_or(CompactError::Shape)?;
        ctx.stage_with(raw, self.count, |first, output: &mut [Raw]| {
            let mut base = 0usize;
            for span in &rows.classes {
                let start = base.max(first);
                let end = (base + span.records).min(first + output.len());
                if start < end {
                    let cycles = source.cycles(span.opcode);
                    output[start - first..end - first]
                        .par_chunks_mut(256)
                        .enumerate()
                        .try_for_each(|(tile, dst)| {
                            let local = start - base + tile * 256;
                            let mut records = [Record::default(); 256];
                            IntegerSlot::read_native_records(
                                witness,
                                span.opcode,
                                local,
                                &mut records[..dst.len()],
                            )?;
                            for ((out, record), &pointer) in
                                dst.iter_mut().zip(&records).zip(&cycles[local..])
                            {
                                if u64::from(pointer) >= trace_rows {
                                    return Err(CompactError::Pointer {
                                        pointer,
                                        trace_rows,
                                    }
                                    .into());
                                }
                                *out = Raw::new(record, pointer);
                            }
                            Ok::<_, RecordError>(())
                        })?;
                }
                base += span.records;
            }
            Ok::<_, RecordError>(())
        })
    }

    pub(super) fn splits(
        &self,
        rows: &PayloadLayout,
        records: &FoldedRecords,
        mut jobs: &[(PieceClass, &Omega)],
    ) -> Result<Vec<F128>, RecordError> {
        if self.raw_reader.is_none() {
            return Err(CompactError::Binding.into());
        }
        let ctx = &records.payload.ctx;
        let mut result = Vec::with_capacity(jobs.len());
        // Keep whole jobs in each packet so the GPU reduces all of a job's terms.
        while !jobs.is_empty() {
            let mut budget = MAX_TERMS;
            let mut plan = SplitPlan::default();
            let mut len = 0;
            for &(class, weight) in jobs {
                let Some(rest) = budget.checked_sub(weight.term_count().max(1)) else {
                    break;
                };
                budget = rest;
                let (opcode, read) = LeafSource::of_class(class).ok_or(CompactError::Shape)?;
                let mut first = 0;
                let span = rows
                    .classes
                    .iter()
                    .find(|span| {
                        if span.opcode == opcode {
                            return true;
                        }
                        first += span.records;
                        false
                    })
                    .ok_or(CompactError::Shape)?;
                plan.add_native(
                    opcode,
                    read,
                    weight,
                    [first, span.records, span.logical.start, span.stride],
                )?;
                len += 1;
            }
            if len == 0 {
                return Err(CompactError::Shape.into());
            }
            jobs = &jobs[len..];
            let (mut args, descriptors, factors) = plan.packet();
            if args.scratch_fields() == 0 {
                result.resize(result.len() + len, F128::default());
                continue;
            }
            let descriptors =
                DeviceTable::from_host(ctx, self.descriptors, &pack_words(&descriptors))?;
            let factors = DeviceTable::from_host(ctx, self.factors, &pack_words(&factors))?;
            let scratch = ctx.reserve(self.scratch, args.scratch_fields())?;
            let replies = ctx.reserve(self.replies, len)?;
            let tables = [
                &records.payload,
                &records.raw,
                &descriptors,
                &factors,
                &scratch,
                &replies,
            ];
            args.bind_native(tables.map(|table| table.device().addr() as u64));
            ctx.launch("BitZ native splits", tables.into_iter(), |stream| {
                project(stream, &args)
            })?;
            result.extend(replies.to_host()?);
        }
        Ok(result)
    }
}

#[cfg_attr(
    feature = "cuda",
    expect(unsafe_code, reason = "launch checked native record kernel")
)]
fn pack(stream: Handle, args: &PackArgs) -> Status {
    #[cfg(feature = "cuda")]
    {
        unsafe extern "C" {
            fn binary_jolt_launch_bitz_witness(stream: Handle, args: *const PackArgs) -> Status;
        }
        // SAFETY: each launch uses the class's live record range and generated logical stride.
        SchedulePlan::bitz_launch("binary_jolt_launch_bitz_witness", || unsafe {
            binary_jolt_launch_bitz_witness(stream, args)
        })
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (stream, args);
        resident_unlinked()
    }
}

#[cfg_attr(
    feature = "cuda",
    expect(unsafe_code, reason = "launch checked native projection")
)]
fn project(stream: Handle, args: &ProjectionArgs) -> Status {
    #[cfg(feature = "cuda")]
    {
        unsafe extern "C" {
            fn binary_jolt_launch_bitz_records_projection(
                stream: Handle,
                args: *const ProjectionArgs,
            ) -> Status;
        }
        // SAFETY: the projection refers only to the leased inputs and outputs of this packet.
        SchedulePlan::bitz_launch("binary_jolt_launch_bitz_records_projection", || unsafe {
            binary_jolt_launch_bitz_records_projection(stream, args)
        })
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (stream, args);
        resident_unlinked()
    }
}

#[cfg(all(test, feature = "test-utils"))]
#[expect(
    unsafe_code,
    reason = "the host kernels borrow the fixture arrays synchronously"
)]
mod tests {
    use super::*;
    use crate::bitz::compact::folded::tests::{layout_for, B};
    use crate::device::fits;
    use binary_jolt_arith::integer::{MOpcode, RecordFlag, RecordWord};
    use binary_jolt_arith::{Addon, Configuration, Layout};
    use binary_jolt_prover::bitz::piop::Witness;
    use binary_jolt_prover::bitz::placement;
    use binary_jolt_prover::bitz::witness::{grouped, SplitKernels};
    use binary_jolt_prover::integer::IntegerRecords;
    use binary_jolt_verifier::bitz::bridge::weights::OmegaTensor;
    use std::error::Error;

    extern "C" {
        fn binary_jolt_bitz_witness_host(args: *const PackArgs);
        fn binary_jolt_bitz_records_projection_host(args: *const ProjectionArgs);
    }

    // keep: (b) the placed arena preserves Raw through OUTER without granting a reader.
    #[test]
    fn raw_capacity_is_independent_of_access() -> Result<(), Box<dyn Error>> {
        let layout = layout_for(&B, 3);
        let rows = PayloadLayout::from_counts(layout.m_blocks().map(|(op, b)| (op, b.records)))?;
        let mut control = Shape::new(16, 1, Vec::new());
        let mut placed = Shape::new(16, 1, Vec::new());
        let reader = NativeLayout::declare(&mut control, &layout, &rows, None)?;
        let compact = NativeLayout::declare(&mut placed, &layout, &rows, Some(MAX_TERMS))?;
        let raw = reader.raw_reader.ok_or(CompactError::Binding)?;
        assert!(compact.raw_reader.is_none());
        let outer = placed.table::<F128>(8, OUTER..=OUTER)?;
        let plan = fits(&placed)?;
        let reserve = &plan.tables[raw.index];
        assert!(!reserve.shares.contains(&outer.index));
        Ok(())
    }

    // keep: (b) wide Segment tiles bind non-zero upper slots across split tiles, check tile fit, and preserve InWord.
    #[test]
    fn wide_segment_upper_tiles_verify_bounds_and_ranks() -> Result<(), Box<dyn Error>> {
        let layout = Layout::new_with_configuration(4, 5, 0, Configuration::RV64I.with(Addon::M))?;
        let mut counts = [0u64; MOpcode::ALL.len()];
        counts[MOpcode::MUL as usize] = 3;
        counts[MOpcode::MULW as usize] = 5;
        let seg = RecordPlacement::new(&layout, 8, &counts, &[])?;
        let seg_rects = seg.record_rects().ok_or(CompactError::Shape)?;
        let seg_advice = seg.advice().ok_or(CompactError::Shape)?;
        assert_eq!(seg_advice.upper_cells(), Some(UpperCells::Segment));
        assert!(seg.upper_rect().is_none());
        let log_stride = seg_advice.upper_log_stride().ok_or(CompactError::Shape)?;
        let wide_tiles: Vec<_> = seg
            .tiles()
            .iter()
            .filter(|t| t.class_id == MOpcode::MUL)
            .collect();
        assert_eq!(wide_tiles.len(), 2);
        for (tile, expected_rank) in wide_tiles.iter().zip([0u64, 2]) {
            let count = 1_u64 << tile.log_size;
            let (upper, local) = seg
                .upper_span(tile.global_start)
                .ok_or(CompactError::Shape)?;
            assert_eq!(upper.records(), expected_rank..expected_rank + count);
            assert_eq!(local, 0);
            let built = Tile::new(&seg, &seg_rects, tile.global_start, count)?;
            assert_eq!(built.interleaved, 0);
            assert_eq!(built.upper.width, 1 << log_stride);
            assert_eq!(built.upper.first, local << log_stride);
            assert_eq!(
                built.upper.origin,
                upper.rect.row * SHEET_COLUMNS as u64 + upper.rect.column as u64
            );
            assert_eq!(built.upper.log_columns, upper.rect.log_columns);
        }
        let overflow = Tile::new(&seg, &seg_rects, wide_tiles[1].global_start, 4);
        assert!(matches!(overflow, Err(CompactError::Shape)));

        counts[MOpcode::MULW as usize] = 1;
        let in_word = RecordPlacement::new(&layout, 8, &counts, &[])?;
        let in_word_rects = in_word.record_rects().ok_or(CompactError::Shape)?;
        assert_eq!(
            in_word.advice().and_then(|a| a.upper_cells()),
            Some(UpperCells::InWord)
        );
        let first_wide = in_word
            .tiles()
            .iter()
            .find(|t| t.class_id == MOpcode::MUL)
            .ok_or(CompactError::Shape)?;
        let built = Tile::new(
            &in_word,
            &in_word_rects,
            first_wide.global_start,
            1_u64 << first_wide.log_size,
        )?;
        assert_eq!(built.interleaved, 1);
        assert_eq!(built.upper.width, 0);
        Ok(())
    }

    // keep: (d) the device packs all M views and evaluates ordered native and decoder splits exactly.
    #[test]
    fn packed_views_and_splits_match_cpu() -> Result<(), Box<dyn Error>> {
        let single = MOpcode::ALL.map(|opcode| (opcode, 0));
        for (opcode, narrow) in single
            .into_iter()
            .chain([(MOpcode::MUL, 1), (MOpcode::MUL, 5)])
        {
            let records = [
                opcode.encode(u64::MAX, 5),
                opcode.encode(13, 0),
                Record {
                    position: 43,
                    overflow: true,
                    ..opcode.encode(1 << 63, u64::MAX)
                },
            ];
            let mut witness = Witness::default();
            witness.records[opcode as usize] = records.to_vec();
            let cpu = SplitKernels::new(&witness)?;
            let layout =
                Layout::new_with_configuration(4, 5, 0, Configuration::RV64I.with(Addon::M))?;
            let indices = [0u32, 0x5a, 255];
            let mut produced = indices
                .map(u64::from)
                .into_iter()
                .zip(records)
                .map(|(cycle, r)| (cycle, opcode, r.advice))
                .collect::<Vec<_>>();
            produced.extend((1..=narrow).map(|i| (i, MOpcode::MULW, i)));
            produced.sort_by_key(|record| record.0);
            let retained = IntegerRecords::new(&produced)?;
            let counts = retained.counts().map(|count| count as u64);
            let placement = RecordPlacement::new(&layout, 8, &counts, &[])?;
            let rects = placement.record_rects().ok_or(CompactError::Shape)?;
            let pointer = placement.pointer().ok_or(CompactError::Shape)?;
            let expected_upper = match narrow {
                0 => None,
                1 => Some(UpperCells::InWord),
                _ => Some(UpperCells::Segment),
            };
            assert_eq!(
                placement.advice().and_then(|a| a.upper_cells()),
                expected_upper
            );
            let mut raw = [Raw([u64::MAX; 5]); 3];
            let mut rows = vec![[0u64; 4]; 1 << placement.geometry().log_rows()];
            let mut trace = [[0u64; 256]; 4];
            for (record, cycle) in records.iter().zip(indices) {
                let i = cycle as usize;
                trace[0][i] = record.rs1;
                trace[1][i] = record.rs2;
                trace[2][i] = 17;
                trace[3][i] = record.rd ^ 0x11;
                let digit = |x: u8| (1u64 << x) >> 1;
                rows[i][1] = digit(record.position & 7)
                    | (digit(record.position >> 3) << 7)
                    | (u64::from(record.zero_divisor) << 14)
                    | (u64::from(record.overflow) << 15)
                    | (u64::from(record.keys_differ) << 16);
            }
            placement::write(&mut rows, &placement, &grouped(&retained, pointer)?)?;
            let class = opcode.class();
            let stride = class.logical_bits().div_ceil(8) as usize;
            let mut packed = vec![0xffu8; stride * records.len()];
            let mut cycles = [0u32; 3];
            for tile in placement
                .tiles()
                .iter()
                .filter(|tile| tile.class_id == opcode)
            {
                let first = tile.local_start as usize;
                let count = 1 << tile.log_size;
                let args = PackArgs {
                    records: raw[first..].as_mut_ptr().addr() as u64,
                    gather: Gather {
                        rows: rows.as_ptr().addr() as u64,
                        trace: trace.each_ref().map(|word| word.as_ptr().addr() as u64),
                        columns: [64, 71, 78, 79, 80],
                    },
                    logical: packed[first * stride..].as_mut_ptr().addr() as u64,
                    pointers: cycles[first..].as_mut_ptr().addr() as u64,
                    count,
                    opcode: opcode as u64,
                    tile: Tile::new(&placement, &rects, tile.global_start, count)?,
                };
                // SAFETY: the writer and reader use the same live tile and row domain.
                unsafe { binary_jolt_bitz_witness_host(&raw const args) };
            }
            assert_eq!(cycles, indices);
            for (i, r) in records.iter().enumerate() {
                assert_eq!(raw[i].0, Raw::new(r, indices[i]).0);
            }
            let mut expected = vec![0u8; packed.len()];
            for (record, bytes) in records.iter().zip(expected.chunks_mut(stride)) {
                for view in class.views() {
                    let word = view.kind.value(class.width(), record);
                    for bit in 0..view.kind.width(class.width()) {
                        let target = (view.offset + bit) as usize;
                        bytes[target / 8] |= (((word >> bit) & 1) as u8) << (target % 8);
                    }
                }
            }
            assert_eq!(packed, expected, "{opcode:?}");
            let mut reads = vec![
                LeafSource::Word(RecordWord::Rs1),
                LeafSource::Word(RecordWord::Rs2),
                LeafSource::Word(RecordWord::Rd),
                LeafSource::Word(RecordWord::Advice),
            ];
            reads.extend(RecordFlag::ALL.map(LeafSource::Flag));
            if matches!(opcode, MOpcode::REM | MOpcode::REMW) {
                reads.extend([LeafSource::Quotient, LeafSource::Gap]);
            }
            let mut plan = SplitPlan::default();
            let mut expected = Vec::new();
            for read in reads {
                let table = (1..=read.bits().width() * 2)
                    .map(|v| F128::from_raw(v as u128))
                    .collect();
                let term = OmegaTensor::new(0, vec![F128::from_raw(17)], read.bits(), table)?;
                let omega = Omega::tensors(vec![term])?;
                expected.extend(cpu.evaluate(read.class(opcode), &[&omega])?);
                plan.add_native(opcode, read, &omega, [0, 3, 0, stride])?;
            }
            let (mut args, descriptors, factors) = plan.packet();
            let mut scratch = vec![F128::default(); args.scratch_fields()];
            let mut replies = vec![F128::default(); expected.len()];
            args.bind_native([
                packed.as_ptr().addr() as u64,
                raw.as_ptr().addr() as u64,
                descriptors.as_ptr().addr() as u64,
                factors.as_ptr().addr() as u64,
                scratch.as_mut_ptr().addr() as u64,
                replies.as_mut_ptr().addr() as u64,
            ]);
            // SAFETY: descriptors index three live records, the packet factors and sized outputs.
            unsafe { binary_jolt_bitz_records_projection_host(&raw const args) };
            assert_eq!(replies, expected, "{opcode:?}");
        }
        Ok(())
    }
}
