//! Sparse cycle columns as ordered segments. Each segment holds strictly
//! increasing `u32` cycle indices with nonzero values, all below the next
//! segment's first index, and each parallel task owns one segment. A pair
//! split across a boundary belongs to the earlier segment, which reads the
//! next segment's first entry, so each bind can update the values in place.

use super::sparse::SparseCycleError;
use crate::par::{Cut, PartIter};
use crate::round::bind_pair;
use jolt_field::{One, Zero, F128};
use jolt_utils::unsafe_allocate_zero_vec;
use rayon::prelude::*;
use std::mem::size_of;
use std::ops::{Deref, Range};
use std::sync::{Arc, OnceLock};

/// Entries per segment cut from a flat list, and candidates per gather tile.
pub(super) const RUN: usize = 1 << 14;

#[derive(Clone, Debug, Default)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct Segment<I = Arc<Indices>> {
    indices: I,
    values: Vec<F128>,
}

#[derive(Debug, Default)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct Indices {
    cycles: Vec<u32>,
    folded: OnceLock<Box<Folded>>,
}

#[derive(Debug)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct Folded {
    indices: Arc<Indices>,
    alternative: OnceLock<Box<Self>>,
}

impl Deref for Indices {
    type Target = [u32];

    fn deref(&self) -> &[u32] {
        &self.cycles
    }
}

impl Indices {
    fn shared(cycles: Vec<u32>) -> Arc<Self> {
        Arc::new(Self {
            cycles,
            folded: OnceLock::new(),
        })
    }

    // Keep one stream per distinct cancellation pattern. A column that
    // diverges can borrow the matching prefix until it finds or creates its own stream.
    fn bind_shared(&self, output: impl Iterator<Item = u32>) -> Arc<Self> {
        let mut output = output.peekable();
        let mut prefix: &[u32] = &[];
        let mut slot = &self.folded;
        loop {
            let mut published = false;
            let folded = slot.get_or_init(|| {
                published = true;
                let cycles = prefix.iter().copied().chain(output.by_ref()).collect();
                Box::new(Folded {
                    indices: Self::shared(cycles),
                    alternative: OnceLock::new(),
                })
            });
            let indices = &folded.indices;
            if published {
                return Arc::clone(indices);
            }
            if indices.starts_with(prefix) {
                let mut at = prefix.len();
                while let Some(&index) = output.peek() {
                    if indices.get(at) != Some(&index) {
                        break;
                    }
                    let _ = output.next();
                    at += 1;
                }
                if at == indices.len() && output.peek().is_none() {
                    return Arc::clone(indices);
                }
                prefix = &indices[..at];
            }
            slot = &folded.alternative;
        }
    }
}

type Buffer = Segment<Vec<u32>>;

impl Buffer {
    fn push(&mut self, index: u32, value: F128) {
        self.indices.push(index);
        self.values.push(value);
    }

    fn finish(self) -> Segment {
        Segment {
            indices: Indices::shared(self.indices),
            values: self.values,
        }
    }
}

impl Segment {
    fn first(&self) -> u32 {
        self.indices[0]
    }

    fn last(&self) -> u32 {
        self.indices[self.indices.len() - 1]
    }

    /// Sorted `entries` with equal neighbours summed and zeros dropped.
    fn coalesced(entries: &[(usize, F128)]) -> Self {
        let mut segment = Buffer::default();
        let mut at = 0;
        while at < entries.len() {
            let (index, mut value) = entries[at];
            at += 1;
            while at < entries.len() && entries[at].0 == index {
                value += entries[at].1;
                at += 1;
            }
            if !value.is_zero() {
                segment.push(index as u32, value);
            }
        }
        segment.finish()
    }

    /// Binds the low cycle variable in place with `weights = [1 + r, r]`,
    /// skipping a first entry the previous segment's last pair consumed and
    /// completing the last pair with `carry`, the next segment's first value.
    fn bind(&mut self, weights: [F128; 2], skip: bool, carry: Option<F128>) {
        let Self { indices, values } = self;
        let mut read = usize::from(skip);
        let mut write = 0;
        let mut next = |cycles: &[u32]| {
            while let Some(&index) = cycles.get(read) {
                let first = values[read];
                read += 1;
                let value = if read < cycles.len() && cycles[read] >> 1 == index >> 1 {
                    read += 1;
                    bind_pair(first, values[read - 1], weights[1])
                } else if let Some(high) = carry.filter(|_| read == cycles.len()) {
                    bind_pair(first, high, weights[1])
                } else {
                    first * weights[(index & 1) as usize]
                };
                if !value.is_zero() {
                    values[write] = value;
                    write += 1;
                    return Some(index >> 1);
                }
            }
            None
        };
        if let Some(unique) = Arc::get_mut(indices).filter(|i| i.folded.get().is_none()) {
            let mut at = 0;
            while let Some(index) = next(&unique.cycles) {
                unique.cycles[at] = index;
                at += 1;
            }
            unique.cycles.truncate(at);
        } else {
            *indices = indices.bind_shared(std::iter::from_fn(|| next(indices)));
        }
        values.truncate(write);
    }
}

#[derive(Debug, Default)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub struct CycleSupport {
    /// Nonempty, in cycle order.
    segments: Vec<Segment>,
}

/// Copies each segment in its own task; a derived clone copies them in turn.
impl Clone for CycleSupport {
    fn clone(&self) -> Self {
        Self {
            segments: self.segments.par_iter().cloned().collect(),
        }
    }
}

/// Segments per compaction block: each block moves its nonempty segments
/// into its own range of the output.
const BLOCK: usize = 64;

/// Exclusive prefix sums of `lens`, with the total last.
fn offsets(lens: &[usize]) -> Vec<usize> {
    std::iter::once(0)
        .chain(lens.iter().scan(0, |total, &len| {
            *total += len;
            Some(*total)
        }))
        .collect()
}

/// One gather tile's pushes, one segment per output column.
pub struct Pushes(Vec<Buffer>);

impl Pushes {
    /// Records `value` at `cycle` in `column`; zero values are dropped.
    pub fn push(&mut self, column: usize, cycle: u32, value: F128) {
        if !value.is_zero() {
            self.0[column].push(cycle, value);
        }
    }
}

/// Columns whose nonzero cycles have agreed so far in this segment.
struct IndexStream {
    columns: Vec<usize>,
    indices: Vec<u32>,
}

impl IndexStream {
    fn append(&mut self, cycle: u32, sums: &[F128], values: &mut [Vec<F128>]) -> Option<Self> {
        if self.columns.iter().all(|&i| sums[i].is_zero()) {
            return None;
        }
        // Only a cancellation or an inactive source can separate equal prefixes.
        let mut omitted = Vec::new();
        self.columns.retain(|&i| {
            if sums[i].is_zero() {
                omitted.push(i);
                false
            } else {
                values[i].push(sums[i]);
                true
            }
        });
        let split = (!omitted.is_empty()).then(|| Self {
            columns: omitted,
            indices: self.indices.clone(),
        });
        self.indices.push(cycle);
        split
    }
}

/// A gathered column, before any sort its pushes needed.
pub struct Gathered {
    support: CycleSupport,
    increasing: bool,
}

impl Gathered {
    /// Whether the pushes already strictly increased.
    pub fn increasing(&self) -> bool {
        self.increasing
    }

    /// The support, sorted and coalesced when the pushes were out of order or repeated.
    pub fn into_support(self) -> CycleSupport {
        if self.increasing {
            return self.support;
        }
        let mut entries = self.support.flatten();
        entries.par_sort_unstable_by_key(|&(index, _)| index);
        CycleSupport::coalesced(&entries)
    }
}

impl CycleSupport {
    /// Drops empty segments. Each block of segments moves its nonempty ones
    /// into a disjoint range of the output and frees the rest on its worker.
    fn new(segments: Vec<Segment>) -> Self {
        let live = |segment: &Segment| !segment.indices.is_empty();
        let counts: Vec<usize> = (segments.par_chunks(BLOCK))
            .map(|block| block.iter().filter(|segment| live(segment)).count())
            .collect();
        let bounds = offsets(&counts);
        if bounds[counts.len()] == segments.len() {
            return Self { segments };
        }
        let mut kept: Vec<_> = (0..bounds[counts.len()])
            .into_par_iter()
            .map(|_| Segment::default())
            .collect();
        PartIter(Cut::new(&mut kept, &bounds))
            .zip(segments.into_par_iter().chunks(BLOCK))
            .for_each(|(out, block)| {
                for (slot, segment) in out.iter_mut().zip(block.into_iter().filter(live)) {
                    *slot = segment;
                }
            });
        Self { segments: kept }
    }

    pub fn len(&self) -> usize {
        self.segments
            .par_iter()
            .map(|segment| segment.indices.len())
            .sum()
    }

    pub fn is_empty(&self) -> bool {
        self.segments.is_empty()
    }

    /// The largest cycle on the support.
    pub fn last(&self) -> Option<usize> {
        self.segments.last().map(|segment| segment.last() as usize)
    }

    pub(super) fn bytes(&self) -> usize {
        (self.segments.par_iter())
            .map(|segment| {
                (segment.indices.cycles.capacity() * size_of::<u32>())
                    .div_ceil(Arc::strong_count(&segment.indices))
                    + segment.values.capacity() * size_of::<F128>()
            })
            .sum()
    }

    /// Parallel arrays of cycle indices and values in cycle order.
    pub fn segments(&self) -> impl ExactSizeIterator<Item = (&[u32], &[F128])> {
        self.segments
            .iter()
            .map(|segment| (segment.indices.cycles.as_slice(), segment.values.as_slice()))
    }

    /// `(cycle, value)` pairs in cycle order.
    pub fn entries(&self) -> impl ParallelIterator<Item = (usize, F128)> + '_ {
        self.segments.par_iter().flat_map_iter(|segment| {
            (segment.indices.iter().zip(&segment.values))
                .map(|(&index, &value)| (index as usize, value))
        })
    }

    /// The entries as one list, each segment copying into its own range.
    pub fn flatten(&self) -> Vec<(usize, F128)> {
        let lens: Vec<usize> = (self.segments.par_iter())
            .map(|segment| segment.indices.len())
            .collect();
        let bounds = offsets(&lens);
        let mut entries: Vec<_> = (0..bounds[lens.len()])
            .into_par_iter()
            .map(|_| (0, F128::zero()))
            .collect();
        PartIter(Cut::new(&mut entries, &bounds))
            .zip(&self.segments)
            .for_each(|(out, segment)| {
                for (entry, (&index, &value)) in out
                    .iter_mut()
                    .zip(segment.indices.iter().zip(&segment.values))
                {
                    *entry = (index as usize, value);
                }
            });
        entries
    }

    /// The segment and offset of the first entry at or after `cycle`.
    fn position(&self, cycle: usize) -> (usize, usize) {
        let segment = (self.segments).partition_point(|segment| (segment.last() as usize) < cycle);
        let at = self.segments.get(segment).map_or(0, |segment| {
            (segment.indices).partition_point(|&index| (index as usize) < cycle)
        });
        (segment, at)
    }

    /// The value at `cycle`, zero off the support.
    pub fn at(&self, cycle: usize) -> F128 {
        let (segment, at) = self.position(cycle);
        (self.segments.get(segment))
            .filter(|segment| segment.indices[at] as usize == cycle)
            .map_or(F128::zero(), |segment| segment.values[at])
    }

    /// The entries with cycles in `cycles`, in order.
    pub(crate) fn cursor(&self, cycles: Range<usize>) -> Cursor<'_> {
        let (segment, at) = self.position(cycles.start);
        Cursor {
            segments: &self.segments,
            segment,
            at,
            end: cycles.end,
        }
    }

    /// The nonzero values at cycles in `range`, in cycle order.
    pub fn entries_in(&self, range: Range<usize>) -> impl Iterator<Item = (usize, F128)> + '_ {
        let mut cursor = self.cursor(range);
        std::iter::from_fn(move || {
            let entry = cursor.peek()?;
            cursor.advance();
            Some(entry)
        })
    }

    /// Unordered entries with repeated cycles, each a `u32`. Entries that
    /// are already in cycle order skip the sort.
    pub fn from_entries(mut entries: Vec<(usize, F128)>) -> Result<Self, SparseCycleError> {
        if let Some(&(index, _)) =
            (entries.par_iter()).find_first(|&&(index, _)| u32::try_from(index).is_err())
        {
            return Err(SparseCycleError::Index {
                index,
                domain: u32::MAX as usize + 1,
            });
        }
        if !entries.par_windows(2).all(|pair| pair[0].0 <= pair[1].0) {
            entries.par_sort_unstable_by_key(|&(index, _)| index);
        }
        Ok(Self::coalesced(&entries))
    }

    /// The nonzero values of a table over at most `2^32` cycles, one segment
    /// per `RUN` cycles.
    pub(super) fn from_dense(values: &[F128]) -> Self {
        Self::new(
            (values.par_chunks(RUN).enumerate())
                .map(|(run, values)| {
                    let mut segment = Buffer::default();
                    for (offset, &value) in values.iter().enumerate() {
                        if !value.is_zero() {
                            segment.push((run * RUN + offset) as u32, value);
                        }
                    }
                    segment.finish()
                })
                .collect(),
        )
    }

    /// Sorted `entries` with repeats, cut near every `RUN`-th entry where the
    /// cycle changes, so no segment splits a cycle.
    fn coalesced(entries: &[(usize, F128)]) -> Self {
        let len = entries.len();
        let bounds: Vec<usize> = (0..=len.div_ceil(RUN))
            .into_par_iter()
            .map(|run| {
                let mut at = (run * RUN).min(len);
                while 0 < at && at < len && entries[at - 1].0 == entries[at].0 {
                    at += 1;
                }
                at
            })
            .collect();
        Self::new(
            (bounds.par_windows(2))
                .map(|run| Segment::coalesced(&entries[run[0]..run[1]]))
                .collect(),
        )
    }

    /// The pointwise sum of ordered supports. The cycle domain splits at the
    /// first cycle of every segment of every support, so each range holds at
    /// most one segment's entries from each support and merges in its own
    /// task. Equal cycles fall in one range.
    pub fn merge(supports: &[&Self]) -> Self {
        let lens: Vec<usize> = supports
            .iter()
            .map(|support| support.segments.len())
            .collect();
        let bounds = offsets(&lens);
        let mut starts = vec![0; bounds[lens.len()]];
        PartIter(Cut::new(&mut starts, &bounds))
            .zip(supports)
            .for_each(|(out, support)| {
                (out.par_iter_mut())
                    .zip(&support.segments)
                    .for_each(|(start, segment)| *start = segment.first() as usize);
            });
        starts.par_sort_unstable();
        let range = |at: usize| match at {
            0 => 0..starts.get(1).copied().unwrap_or(usize::MAX),
            at => starts[at]..starts.get(at + 1).copied().unwrap_or(usize::MAX),
        };
        Self::new(
            (0..starts.len())
                .into_par_iter()
                .map(|at| {
                    let cycles = range(at);
                    let mut cursors: Vec<_> = (supports.iter())
                        .map(|support| support.cursor(cycles.clone()))
                        .collect();
                    let mut merged = Buffer::default();
                    while let Some(index) = cursors
                        .iter()
                        .filter_map(|cursor| cursor.peek())
                        .map(|(index, _)| index)
                        .min()
                    {
                        let mut value = F128::zero();
                        for cursor in &mut cursors {
                            if let Some((_, summand)) = cursor.peek().filter(|&(at, _)| at == index)
                            {
                                value += summand;
                                cursor.advance();
                            }
                        }
                        if !value.is_zero() {
                            merged.push(index as u32, value);
                        }
                    }
                    merged.finish()
                })
                .collect(),
        )
    }

    /// Gathers `columns` supports from `len` ordered candidates in parallel
    /// tiles. `emit(i, pushes)` pushes candidate `i`'s entries, and each
    /// tile's pushes become that column's next segment. The first error in
    /// candidate order wins.
    pub fn gather<E: Send>(
        len: usize,
        columns: usize,
        emit: impl Fn(usize, &mut Pushes) -> Result<(), E> + Sync,
    ) -> Result<Vec<Gathered>, E> {
        let mut tiles: Vec<Result<Vec<Segment>, E>> = (0..len.div_ceil(RUN))
            .into_par_iter()
            .map(|tile| {
                let mut pushes = Pushes(vec![Buffer::default(); columns]);
                for candidate in tile * RUN..len.min((tile + 1) * RUN) {
                    emit(candidate, &mut pushes)?;
                }
                Ok(pushes.0.into_iter().map(Buffer::finish).collect())
            })
            .collect();
        if let Some(failed) = tiles.par_iter_mut().position_first(|tile| tile.is_err()) {
            let _ = tiles.swap_remove(failed)?;
        }
        let tiles = (tiles.into_par_iter())
            .map(Result::unwrap_or_default)
            .collect();
        Ok(Self::gathered(tiles, columns))
    }

    /// Gather sparse columns together. Each job iterates (cycle, record) in cycle
    /// order. Keeping all records of a cycle in one job avoids a second sort.
    pub fn gather_sorted<I: Iterator<Item = (u32, usize)> + Send>(
        jobs: impl IndexedParallelIterator<Item = I>,
        columns: usize,
        accumulate: impl Fn(usize, &mut [F128]) + Sync,
    ) -> Vec<Gathered> {
        let tiles = jobs
            .map(|mut records| {
                let mut streams = vec![IndexStream {
                    columns: (0..columns).collect(),
                    indices: Vec::new(),
                }];
                let mut values = vec![Vec::new(); columns];
                let mut sums = vec![F128::zero(); columns];
                let mut next = records.next();
                while let Some((cycle, record)) = next {
                    sums.fill(F128::zero());
                    accumulate(record, &mut sums);
                    next = records.next();
                    while let Some((_, record)) = next.filter(|&(index, _)| index == cycle) {
                        accumulate(record, &mut sums);
                        next = records.next();
                    }
                    for i in 0..streams.len() {
                        if let Some(split) = streams[i].append(cycle, &sums, &mut values) {
                            streams.push(split);
                        }
                    }
                }
                let mut segments = vec![Segment::default(); columns];
                for stream in streams {
                    let indices = Indices::shared(stream.indices);
                    for column in stream.columns {
                        segments[column] = Segment {
                            indices: Arc::clone(&indices),
                            values: std::mem::take(&mut values[column]),
                        };
                    }
                }
                segments
            })
            .collect();
        Self::gathered(tiles, columns)
    }

    fn gathered(mut tiles: Vec<Vec<Segment>>, columns: usize) -> Vec<Gathered> {
        let mut gathered: Vec<_> = (0..columns)
            .map(|_| {
                let support = Self::new(
                    (tiles.par_iter_mut())
                        .map(|tile| tile.pop().unwrap_or_default())
                        .collect(),
                );
                Gathered {
                    increasing: support.increasing(),
                    support,
                }
            })
            .collect();
        tiles.into_par_iter().for_each(drop);
        gathered.reverse();
        gathered
    }

    fn increasing(&self) -> bool {
        let segments = &self.segments;
        segments
            .par_iter()
            .all(|segment| segment.indices.windows(2).all(|pair| pair[0] < pair[1]))
            && segments
                .par_windows(2)
                .all(|pair| pair[0].last() < pair[1].first())
    }

    /// The first value of segment `segment + 1` when it completes the last
    /// pair of `segment`.
    fn carry(&self, segment: usize) -> Option<F128> {
        let last = self.segments[segment].last();
        (self.segments.get(segment + 1))
            .filter(|next| last & 1 == 0 && next.first() == last + 1)
            .map(|next| next.values[0])
    }

    /// The occupied pairs `(pair, [low, high])`, each segment's in its own task.
    pub fn pairs(&self) -> impl ParallelIterator<Item = (usize, [F128; 2])> + '_ {
        (self.segments.par_iter().enumerate()).flat_map_iter(move |(at, segment)| {
            let carry = self.carry(at);
            let mut read = usize::from(
                at.checked_sub(1)
                    .is_some_and(|previous| self.carry(previous).is_some()),
            );
            std::iter::from_fn(move || {
                let index = *segment.indices.get(read)?;
                let mut values = [F128::zero(); 2];
                values[(index & 1) as usize] = segment.values[read];
                read += 1;
                if index & 1 == 0 {
                    match segment.indices.get(read) {
                        Some(&next) if next == index + 1 => {
                            values[1] = segment.values[read];
                            read += 1;
                        }
                        None => values[1] = carry.unwrap_or_default(),
                        Some(_) => {}
                    }
                }
                Some(((index >> 1) as usize, values))
            })
        })
    }

    /// Binds the low cycle variable to `challenge`, each segment in place.
    pub fn bind(&mut self, challenge: F128) {
        let weights = [F128::one() + challenge, challenge];
        let carries: Vec<Option<F128>> = (0..self.segments.len())
            .into_par_iter()
            .map(|segment| self.carry(segment))
            .collect();
        (self.segments.par_iter_mut().enumerate()).for_each(|(segment, entries)| {
            let skip = segment
                .checked_sub(1)
                .is_some_and(|previous| carries[previous].is_some());
            entries.bind(weights, skip, carries[segment]);
        });
        *self = Self::new(std::mem::take(&mut self.segments));
    }

    /// When more than `above` entries remain, moves the support into a dense
    /// table over `domain` cycles and empties it. Each segment scatters into
    /// its own range and is freed by the worker that read it.
    pub(super) fn densify(&mut self, domain: usize, above: usize) -> Option<Vec<F128>> {
        if self.len() <= above {
            return None;
        }
        let segments = std::mem::take(&mut self.segments);
        let parts = segments.len();
        let starts: Vec<usize> = (0..=parts)
            .into_par_iter()
            .map(|part| match part {
                0 => 0,
                part if part == parts => domain,
                part => segments[part].first() as usize,
            })
            .collect();
        let mut table = unsafe_allocate_zero_vec(domain);
        PartIter(Cut::new(&mut table, &starts))
            .zip(segments)
            .zip(&starts)
            .for_each(|((out, segment), &start)| {
                for (&index, &value) in segment.indices.iter().zip(&segment.values) {
                    out[index as usize - start] = value;
                }
            });
        Some(table)
    }
}

/// A support's entries from a starting position up to an end cycle.
pub(crate) struct Cursor<'a> {
    segments: &'a [Segment],
    segment: usize,
    at: usize,
    end: usize,
}

impl Cursor<'_> {
    #[inline]
    pub(crate) fn peek(&self) -> Option<(usize, F128)> {
        let segment = self.segments.get(self.segment)?;
        let index = segment.indices[self.at] as usize;
        (index < self.end).then(|| (index, segment.values[self.at]))
    }

    #[inline]
    pub(crate) fn advance(&mut self) {
        self.at += 1;
        if self.at == self.segments[self.segment].indices.len() {
            self.segment += 1;
            self.at = 0;
        }
    }

    /// The next occupied pair `(pair, [low, high])`.
    pub(super) fn next_pair(&mut self) -> Option<(usize, [F128; 2])> {
        let (cycle, value) = self.peek()?;
        self.advance();
        let mut values = [F128::zero(); 2];
        values[cycle & 1] = value;
        if let Some((_, high)) = self.peek().filter(|&(next, _)| next >> 1 == cycle >> 1) {
            values[1] = high;
            self.advance();
        }
        Some((cycle >> 1, values))
    }

    /// Pair `pair`'s values, for ascending `pair` across calls.
    pub(super) fn pair(&mut self, pair: usize) -> [F128; 2] {
        while self.peek().is_some_and(|(cycle, _)| cycle >> 1 < pair) {
            self.advance();
        }
        match self.peek() {
            Some((cycle, _)) if cycle >> 1 == pair => self
                .next_pair()
                .map_or([F128::zero(); 2], |(_, values)| values),
            _ => [F128::zero(); 2],
        }
    }
}

#[cfg(test)]
mod tests;
