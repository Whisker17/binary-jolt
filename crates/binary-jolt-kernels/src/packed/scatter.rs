//! Cached cycle routing through 256 bytecode-row ranges.
//!
//! Slots are chunk-major; range-relative row offsets and chunk-relative cycle
//! offsets follow the grouped slots. Segment descriptors are range-major, so
//! application scans its metadata sequentially. A scatter evaluates each
//! cycle's weights from its slot and reads no source indices.

use std::mem::size_of;
use std::ops::Range;
use std::sync::Arc;

use jolt_field::F128;
use jolt_utils::unsafe_allocate_zero_vec;
use rayon::iter::{IntoParallelIterator, IntoParallelRefMutIterator};
use rayon::prelude::{IndexedParallelIterator, ParallelIterator, ParallelSlice, ParallelSliceMut};
use thiserror::Error;

use crate::par::CycleChunks;
use crate::source::{CycleSource, ValidatedTrace};

const RANGES: usize = 256;
const DIGIT_SNAPSHOT_MAX_CYCLES: usize = 4096;
const DIGIT_SNAPSHOT_MAX_BYTES: usize = 1 << 20;

type EmissionChunk<'a> = (Range<usize>, &'a [u16], &'a mut [F128]);

/// Unrepresentable scatter dimensions or incorrectly sized caller buffers.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ScatterError {
    #[error("bytecode row count {rows} exceeds {limit}")]
    RowCount { rows: usize, limit: usize },
    #[error("cycle chunk length {len} exceeds {limit}")]
    ChunkLength { len: usize, limit: usize },
    #[error("scatter {buffer} with {len} elements of {element_size} bytes cannot be represented")]
    StorageSize {
        buffer: &'static str,
        len: usize,
        element_size: usize,
    },
    #[error("scatter {buffer} has {actual} elements, expected {expected}")]
    BufferLength {
        buffer: &'static str,
        expected: usize,
        actual: usize,
    },
}

fn check_storage<T>(len: usize, buffer: &'static str) -> Result<(), ScatterError> {
    let element_size = size_of::<T>();
    if len
        .checked_mul(element_size)
        .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return Err(ScatterError::StorageSize {
            buffer,
            len,
            element_size,
        });
    }
    Ok(())
}

#[derive(Clone, Copy, Default)]
struct Segment {
    start: u32,
    len: u32,
}

/// Cached partition for summing cycle weights at their bytecode row indices.
///
/// The immutable source must already be checked by [`ValidatedTrace`]. Each
/// cycle has a two-byte chunk-local slot; each slot has a two-byte range-relative
/// row offset and a two-byte chunk-relative cycle offset. Each chunk/range
/// descriptor has a four-byte start and length.
/// Chunks hold at most 65,536 cycles, so their counts and exclusive prefix sums
/// fit `u32`; slot indices fit `u16`. At most 2^24 rows give at most 65,536 rows
/// per range. Construction checks these bounds and representable capacities.
pub struct ScatterPlan<S: CycleSource> {
    _trace: Arc<ValidatedTrace<S>>,
    slots: Vec<u16>,
    row_offsets: Vec<u16>,
    cycle_offsets: Vec<u16>,
    segments: Vec<Segment>,
    cycles: usize,
    rows: usize,
    chunk_len: usize,
    range_len: usize,
    digit_snapshot: Option<Vec<u16>>,
}

impl<S: CycleSource> ScatterPlan<S> {
    /// Count and place destinations in parallel over [`CycleChunks`] at round
    /// zero, independently of the thread count. Each chunk owns disjoint slot
    /// and row-offset slices. A reusable chunk-local index buffer avoids reading
    /// the source twice; prefix arrays retain the range ends for segment assembly.
    /// Rejects more than 2^24 rows or chunks longer than 2^16 cycles before
    /// allocation. One row and fewer than 256 rows use one-row ranges.
    #[expect(
        clippy::expect_used,
        reason = "validated power-of-two cycle count has a representable exponent and round zero"
    )]
    pub fn new(trace: Arc<ValidatedTrace<S>>) -> Result<Self, ScatterError> {
        let source = trace.source();
        let cycles = source.cycles();
        let rows = source.bytecode_rows();
        if rows > 1 << 24 {
            return Err(ScatterError::RowCount {
                rows,
                limit: 1 << 24,
            });
        }
        let chunk_len = CycleChunks::new(cycles.ilog2() as usize, 0)
            .expect("validated cycle geometry")
            .chunk_len();
        if chunk_len > 1 << 16 {
            // The least validated input reaching this error has 2^33 cycles.
            return Err(ScatterError::ChunkLength {
                len: chunk_len,
                limit: 1 << 16,
            });
        }
        let chunks = cycles / chunk_len;
        check_storage::<Segment>(chunks * RANGES, "segments")?;
        check_storage::<u16>(cycles, "slots")?;
        check_storage::<F128>(cycles, "weights")?;
        check_storage::<F128>(rows, "output")?;
        let range_shift = rows.ilog2().saturating_sub(8);
        let range_len = 1 << range_shift;
        let mut slots = vec![0_u16; cycles];
        let mut row_offsets = vec![0_u16; cycles];
        let mut cycle_offsets = vec![0_u16; cycles];
        let mut segments = vec![Segment::default(); chunks * RANGES];
        let mut prefixes = vec![[0_u32; RANGES]; chunks];
        let mut digit_snapshot = (cycles <= DIGIT_SNAPSHOT_MAX_CYCLES
            && source.digit_columns() != 0
            && cycles
                .checked_mul(source.digit_columns())
                .and_then(|entries| entries.checked_mul(size_of::<u16>()))
                .is_some_and(|bytes| bytes <= DIGIT_SNAPSHOT_MAX_BYTES))
        .then(|| vec![0_u16; cycles * source.digit_columns()]);
        if let Some(digits) = &mut digit_snapshot {
            Self::place_chunk::<true>(
                source.as_ref(),
                range_shift,
                range_len,
                0,
                &mut slots,
                &mut row_offsets,
                &mut cycle_offsets,
                &mut prefixes[0],
                &mut Vec::with_capacity(chunk_len),
                digits,
            );
        } else {
            slots
                .par_chunks_mut(chunk_len)
                .zip(row_offsets.par_chunks_mut(chunk_len))
                .zip(cycle_offsets.par_chunks_mut(chunk_len))
                .zip(prefixes.par_iter_mut())
                .enumerate()
                .for_each_init(
                    || Vec::with_capacity(chunk_len),
                    |indices, (chunk, (((slots, row_offsets), cycle_offsets), counts))| {
                        Self::place_chunk::<false>(
                            source.as_ref(),
                            range_shift,
                            range_len,
                            chunk * chunk_len,
                            slots,
                            row_offsets,
                            cycle_offsets,
                            counts,
                            indices,
                            &mut [],
                        );
                    },
                );
        }
        segments
            .par_chunks_mut(chunks)
            .enumerate()
            .for_each(|(range, segments)| {
                for (segment, counts) in segments.iter_mut().zip(&prefixes) {
                    let start = if range == 0 { 0 } else { counts[range - 1] };
                    *segment = Segment {
                        start,
                        len: counts[range] - start,
                    };
                }
            });
        Ok(Self {
            _trace: trace,
            slots,
            row_offsets,
            cycle_offsets,
            segments,
            cycles,
            rows,
            chunk_len,
            range_len,
            digit_snapshot,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one disjoint scatter chunk and its placement geometry"
    )]
    fn place_chunk<const CAPTURE_DIGITS: bool>(
        source: &S,
        range_shift: u32,
        range_len: usize,
        start: usize,
        slots: &mut [u16],
        row_offsets: &mut [u16],
        cycle_offsets: &mut [u16],
        counts: &mut [u32; RANGES],
        indices: &mut Vec<u32>,
        digits: &mut [u16],
    ) {
        indices.clear();
        for cycle in start..start + slots.len() {
            let row = source.bytecode_index(cycle);
            counts[row >> range_shift] += 1;
            indices.push(row as u32);
            if CAPTURE_DIGITS {
                let columns = source.digit_columns();
                let offset = (cycle - start) * columns;
                source.digits(cycle..cycle + 1, &mut digits[offset..offset + columns]);
            }
        }
        let mut cursors = [0_u32; RANGES];
        let mut next = 0_u32;
        for (cursor, count) in cursors.iter_mut().zip(counts.iter_mut()) {
            *cursor = next;
            next += *count;
            *count = next;
        }
        for (cycle, (slot, &row)) in slots.iter_mut().zip(indices.iter()).enumerate() {
            let row = row as usize;
            let cursor = &mut cursors[row >> range_shift];
            *slot = *cursor as u16;
            row_offsets[*cursor as usize] = (row & (range_len - 1)) as u16;
            cycle_offsets[*cursor as usize] = cycle as u16;
            *cursor += 1;
        }
    }

    pub(crate) fn digit_snapshot(&self) -> Option<&[u16]> {
        self.digit_snapshot.as_deref()
    }

    /// Number of cycle weights consumed by a scatter.
    pub fn cycles(&self) -> usize {
        self.cycles
    }
    /// Number of output elements, including unvisited bytecode rows.
    pub fn bytecode_rows(&self) -> usize {
        self.rows
    }

    /// Checked, disjoint emission chunks for a pass fused with other cycle work.
    ///
    /// Checks the exact weight-buffer length before yielding any mutable slice.
    /// Each item binds this plan's global cycle interval to its cycle-ordered
    /// local slots and its exact mutable segment of the caller's buffer. The
    /// intervals are the chunks of `CycleChunks::new(log_t, 0)`. Local slots
    /// form a permutation of `0..segment.len()`: cycle `interval.start + i`
    /// writes its weight to `segment[usize::from(slots[i])]`.
    ///
    /// Initializing every slot with that cycle's weight is required of the
    /// caller, not checked here, and incorrect folded claims are detected by
    /// the verifier. The mutable borrow prevents overlapping application while
    /// the emission iterator or its segments remain in use.
    pub fn emission_chunks<'a>(
        &'a self,
        weights: &'a mut [F128],
    ) -> Result<impl IndexedParallelIterator<Item = EmissionChunk<'a>> + 'a, ScatterError> {
        self.check_weight_length(weights.len())?;
        Ok(self.chunks(weights))
    }

    /// Apply a previously emitted chunk-major buffer, XORing into `output`.
    ///
    /// Checks both exact lengths before changing the output. The caller must
    /// have initialized every slot using [`Self::emission_chunks`];
    /// this weight-to-cycle association is required of the caller, not checked
    /// here, and incorrect folded claims are detected by the verifier.
    pub fn apply_buffer(&self, weights: &[F128], output: &mut [F128]) -> Result<(), ScatterError> {
        self.check_buffers(weights.len(), output.len())?;
        let chunks = self.cycles / self.chunk_len;
        let workers = rayon::current_num_threads();
        output
            .par_chunks_mut(self.range_len)
            .zip(self.segments.par_chunks(chunks))
            .for_each(|(output, segments)| {
                let slots = segments
                    .iter()
                    .map(|segment| segment.len as usize)
                    .sum::<usize>();
                // A hot range splits by row, with every part walking all of
                // the range's slots. Splitting by cycle chunk as `reduce` does
                // would allocate partial tables, and this pass must stay
                // allocation-free once the plan is built.
                let rows = if workers > 1 && slots > self.cycles / workers {
                    output.len().div_ceil(workers.min(4))
                } else {
                    output.len()
                };
                output
                    .par_chunks_mut(rows.max(1))
                    .enumerate()
                    .for_each(|(part, output)| {
                        self.apply_rows(weights, output, segments, part * rows);
                    });
            });
        Ok(())
    }

    /// Adds each emitted weight whose range-relative row lies in
    /// `first_row..first_row + output.len()` into `output`.
    fn apply_rows(
        &self,
        weights: &[F128],
        output: &mut [F128],
        segments: &[Segment],
        first_row: usize,
    ) {
        for (chunk, segment) in segments.iter().enumerate() {
            let start = chunk * self.chunk_len + segment.start as usize;
            let end = start + segment.len as usize;
            for (&row, &weight) in self.row_offsets[start..end]
                .iter()
                .zip(&weights[start..end])
            {
                if let Some(output) = usize::from(row)
                    .checked_sub(first_row)
                    .and_then(|row| output.get_mut(row))
                {
                    *output += weight;
                }
            }
        }
    }

    /// Return `out[i][k] = Σ_{j: bytecode_index(j) = k} weights(j)[i]` for
    /// each of the `N` weights, in one range-major pass over the plan with no
    /// cycle-sized buffer. The callback runs once per cycle and must be a
    /// deterministic function of its argument for deterministic output.
    pub fn scatter<const N: usize>(
        &self,
        weights: impl Fn(usize) -> [F128; N] + Sync,
    ) -> [Vec<F128>; N] {
        let mut outputs: [Vec<F128>; N] =
            std::array::from_fn(|_| unsafe_allocate_zero_vec(self.rows));
        self.reduce(outputs.each_mut().map(Vec::as_mut_slice), |_, cycle| {
            weights(cycle)
        });
        outputs
    }

    fn check_buffers(&self, weights: usize, output: usize) -> Result<(), ScatterError> {
        self.check_weight_length(weights)?;
        if output != self.rows {
            return Err(ScatterError::BufferLength {
                buffer: "output",
                expected: self.rows,
                actual: output,
            });
        }
        Ok(())
    }

    fn check_weight_length(&self, actual: usize) -> Result<(), ScatterError> {
        if actual != self.cycles {
            return Err(ScatterError::BufferLength {
                buffer: "weights",
                expected: self.cycles,
                actual,
            });
        }
        Ok(())
    }

    fn chunks<'a>(
        &'a self,
        weights: &'a mut [F128],
    ) -> impl IndexedParallelIterator<Item = EmissionChunk<'a>> + 'a {
        self.slots
            .par_chunks(self.chunk_len)
            .zip(weights.par_chunks_mut(self.chunk_len))
            .enumerate()
            .map(move |(chunk, (slots, weights))| {
                let start = chunk * self.chunk_len;
                (start..start + self.chunk_len, slots, weights)
            })
    }

    /// XORs `value(slot, cycle)` into the outputs at each slot's row.
    ///
    /// Each range is one task unless it holds more than `cycles / (2 *
    /// workers)` slots. Such a range splits by cycle chunk into parts of about
    /// that many slots, so the cycles of one hot row are evaluated on several
    /// workers. The first part adds into the outputs; each other part sums
    /// into its own range-sized tables, which are added in by row. At most
    /// `2 * workers` parts exceed the first, so the extra tables total at most
    /// `2 * workers * N` range lengths.
    fn reduce<const N: usize>(
        &self,
        outputs: [&mut [F128]; N],
        value: impl Fn(usize, usize) -> [F128; N] + Sync,
    ) {
        let chunks = self.cycles / self.chunk_len;
        let workers = rayon::current_num_threads();
        let part_slots = self.cycles.div_ceil(2 * workers);
        split_rows(outputs, self.range_len)
            .into_par_iter()
            .zip(self.segments.par_chunks(chunks))
            .for_each(|(mut outputs, segments)| {
                let slots = segments
                    .iter()
                    .map(|segment| segment.len as usize)
                    .sum::<usize>();
                let parts = slots.div_ceil(part_slots).min(chunks);
                if workers == 1 || parts <= 1 {
                    self.reduce_segments(&value, &mut outputs, segments, 0);
                    return;
                }
                let span = chunks.div_ceil(parts);
                let rows = outputs.first().map_or(0, |output| output.len());
                let (first, rest) = segments.split_at(span);
                let ((), sums) = rayon::join(
                    || self.reduce_segments(&value, &mut outputs, first, 0),
                    || {
                        rest.par_chunks(span)
                            .enumerate()
                            .map(|(part, segments)| {
                                let mut sums: [Vec<F128>; N] =
                                    std::array::from_fn(|_| unsafe_allocate_zero_vec(rows));
                                self.reduce_segments(
                                    &value,
                                    &mut sums.each_mut().map(Vec::as_mut_slice),
                                    segments,
                                    (part + 1) * span,
                                );
                                sums
                            })
                            .reduce_with(|mut left, right| {
                                for (left, right) in left.iter_mut().zip(&right) {
                                    add_rows(left, right);
                                }
                                left
                            })
                    },
                );
                for (output, sum) in outputs.iter_mut().zip(sums.iter().flatten()) {
                    add_rows(output, sum);
                }
            });
    }

    /// XORs `value(slot, cycle)` at each slot's range-relative row for the
    /// segments of chunks `first_chunk..first_chunk + segments.len()`.
    fn reduce_segments<const N: usize>(
        &self,
        value: &impl Fn(usize, usize) -> [F128; N],
        outputs: &mut [&mut [F128]; N],
        segments: &[Segment],
        first_chunk: usize,
    ) {
        for (chunk, segment) in (first_chunk..).zip(segments) {
            let base = chunk * self.chunk_len;
            let start = base + segment.start as usize;
            let end = start + segment.len as usize;
            for (slot, (&row, &cycle)) in (start..end).zip(
                self.row_offsets[start..end]
                    .iter()
                    .zip(&self.cycle_offsets[start..end]),
            ) {
                let row = usize::from(row);
                for (output, weight) in outputs
                    .iter_mut()
                    .zip(value(slot, base + usize::from(cycle)))
                {
                    // `new` bounds every row offset by the range length.
                    if let Some(output) = output.get_mut(row) {
                        *output += weight;
                    }
                }
            }
        }
    }
}

fn add_rows(output: &mut [F128], sum: &[F128]) {
    for (output, &sum) in output.iter_mut().zip(sum) {
        *output += sum;
    }
}

/// Splits `N` equal-length outputs into row-aligned parts of `rows` rows.
fn split_rows<const N: usize>(outputs: [&mut [F128]; N], rows: usize) -> Vec<[&mut [F128]; N]> {
    let parts = outputs
        .first()
        .map_or(0, |output| output.len().div_ceil(rows));
    let mut columns = outputs.map(|output| output.chunks_mut(rows));
    (0..parts)
        .map(|_| {
            columns
                .each_mut()
                .map(|column| column.next().unwrap_or_default())
        })
        .collect()
}
