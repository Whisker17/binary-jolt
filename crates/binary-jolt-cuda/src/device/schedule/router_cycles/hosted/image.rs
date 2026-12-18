//! The hosted producer's device image, kept as runs of host data until the
//! pinned upload slots take them. A T26 M batch describes about a gigabyte of
//! record weights, so nothing here copies them.

#[cfg(test)]
pub(super) mod carryless;
mod ports;
#[cfg(test)]
mod tests;

use std::borrow::Cow;

use binary_jolt_arith::{BytecodeRow, Variant, SHEET_COLUMNS};
use binary_jolt_kernels::router::cycle::{CycleColumnStorage, SparseCycleColumn};
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_prover::bitz::bridge::sources::{
    CycleColumnSpec, Fetched, NativeKind, NativeRead, PushedRead,
};
use binary_jolt_prover::stages::hosted::device::{CycleOutputSpec, CycleWeightOpening};
use binary_jolt_verifier::bitz::bridge::reads::Read;
use jolt_field::F128;
use rayon::prelude::*;

use super::{packed, shape_error, MAX_WORDS};
use crate::device::schedule::ScheduleError;

// Descriptors are consumed by router_cycles/hosted.cuh.
pub(super) const LIFT: u32 = 1 << 8;
pub(super) const EMBED: u32 = 1 << 9;
const BUCKETED: u32 = 1 << 10;
const BUCKET_CYCLES: usize = 1 << 8;
pub(super) const WORD: u32 = 1;
const BIT: u32 = 2;
const AFFINE: u32 = 3;
pub(super) const FETCHED: u32 = 4;
const POSITION: u32 = 5;
const ONE_HOT: u32 = 6;
pub(super) const SPARSE_WORD: u32 = 7;
const WEIGHTED: u32 = 8;
const SOURCE_ENDPOINT: u32 = 9;
const DENSE_WEIGHT: u32 = 10;
const UNIT_WEIGHTS: u32 = 11;
const WEIGHT_ENDPOINT: u32 = 15;
const STRADDLE_CODE: u32 = 16;
const STRADDLE_ADDRESS: u32 = 17;
const CONST_ONE: u32 = 18;
const DEVICE_WEIGHT: u32 = 19;

/// Fields the image reserves in front for [`Image::finish`].
const META_FIELDS: usize = 3;
/// Cycle indices per field.
const LANES: usize = 4;
/// Fields one host thread writes at a time.
const FILL: usize = 1 << 13;

fn bucket_count(cycles: usize, count: usize) -> usize {
    let buckets = cycles.div_ceil(BUCKET_CYCLES);
    if buckets < 2 || count < LANES * buckets {
        0
    } else {
        buckets
    }
}

pub(super) fn bucket_fields(cycles: usize, count: usize) -> usize {
    let buckets = bucket_count(cycles, count);
    if buckets == 0 {
        0
    } else {
        (buckets + 1).div_ceil(LANES)
    }
}

fn buckets(buckets: usize, lower: impl Fn(usize) -> usize + Sync) -> Vec<F128> {
    if buckets == 0 {
        return Vec::new();
    }
    (0..(buckets + 1).div_ceil(LANES))
        .into_par_iter()
        .map(|field| {
            let mut packed = 0_u128;
            for lane in 0..LANES {
                let bucket = (field * LANES + lane).min(buckets);
                packed |= (lower(bucket * BUCKET_CYCLES) as u128) << (32 * lane);
            }
            F128::from_raw(packed)
        })
        .collect()
}

pub(super) fn device_weight(addr: u64) -> F128 {
    descriptor(DEVICE_WEIGHT, 0, addr)
}

fn descriptor(kind: u32, param: u32, data: u64) -> F128 {
    packed(u64::from(kind) | (u64::from(param) << 32), data)
}

fn endpoint(column: usize, columns: usize, weight: bool) -> Result<u32, ScheduleError> {
    if column >= columns {
        return Err(shape_error());
    }
    narrow(column)?
        .checked_mul(2)
        .and_then(|base| base.checked_add(u32::from(weight)))
        .ok_or_else(shape_error)
}

fn narrow(value: usize) -> Result<u32, ScheduleError> {
    u32::try_from(value).map_err(|_| shape_error())
}

/// Host data for consecutive fields.
#[derive(Debug)]
enum Source<'a> {
    Fields(Cow<'a, [F128]>),
    Scaled(&'a [F128], F128),
    /// One cycle and word to a field.
    Entries(&'a [(usize, u64)]),
    /// [`LANES`] cycles to a field; zeros fill the last one.
    Cycles(CycleList<'a, usize>),
    Indices(CycleList<'a, u32>),
}

impl Source<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Fields(fields) => fields.len(),
            Self::Scaled(fields, _) => fields.len(),
            Self::Entries(entries) => entries.len(),
            Self::Cycles(list) => list.len.div_ceil(LANES),
            Self::Indices(list) => list.len.div_ceil(LANES),
        }
    }

    /// Writes fields `at..at + out.len()`, which lie inside the source.
    fn write(&self, at: usize, out: &mut [F128]) {
        let range = at..at + out.len();
        match self {
            Self::Fields(fields) => out.copy_from_slice(&fields[range]),
            Self::Scaled(fields, scale) => {
                for (field, &value) in out.iter_mut().zip(&fields[range]) {
                    *field = value * *scale;
                }
            }
            Self::Entries(entries) => {
                for (field, &(cycle, word)) in out.iter_mut().zip(&entries[range]) {
                    *field = packed(cycle as u64, word);
                }
            }
            Self::Cycles(list) => list.write(at, out, |cycle| cycle as u32),
            Self::Indices(list) => list.write(at, out, |cycle| cycle),
        }
    }
}

pub(super) fn fetched(row: &BytecodeRow) -> F128 {
    let branch = row
        .variant
        .is_some_and(|variant| variant.branch().is_some());
    let advice = row.variant == Some(Variant::ADVICE);
    packed(row.imm, u64::from(branch) | (u64::from(advice) << 1))
}

/// The concatenation of nonempty cycle slices, each with its first position.
#[derive(Debug)]
struct CycleList<'a, T> {
    slices: Vec<(usize, &'a [T])>,
    len: usize,
}

impl<'a, T: Copy> CycleList<'a, T> {
    fn new(slices: impl Iterator<Item = &'a [T]>) -> Self {
        let mut len = 0;
        let slices = slices
            .filter(|slice| !slice.is_empty())
            .map(|slice| {
                let start = len;
                len += slice.len();
                (start, slice)
            })
            .collect();
        Self { slices, len }
    }

    fn write(&self, at: usize, out: &mut [F128], index: impl Fn(T) -> u32) {
        let first = at * LANES;
        let slice = self
            .slices
            .partition_point(|(start, slice)| start + slice.len() <= first);
        let mut slices = self.slices[slice..].iter();
        let mut cycles = slices
            .next()
            .map_or(&[][..], |&(start, xs)| &xs[first - start..]);
        for field in out {
            if let Some((lanes, rest)) = cycles.split_first_chunk::<LANES>() {
                let [a, b, c, d] = lanes.map(&index).map(u128::from);
                *field = F128::from_raw(a | (b << 32) | (c << 64) | (d << 96));
                cycles = rest;
                continue;
            }
            // A field can straddle several short segments. Only the last field pads with zeroes.
            let mut raw = 0;
            for lane in 0..LANES {
                if cycles.is_empty() {
                    let Some(&(_, next)) = slices.next() else {
                        break;
                    };
                    cycles = next;
                }
                raw |= u128::from(index(cycles[0])) << (32 * lane);
                cycles = &cycles[1..];
            }
            *field = F128::from_raw(raw);
        }
    }
}

impl CycleList<'_, u32> {
    fn lower(&self, cycle: usize) -> usize {
        let part = self
            .slices
            .partition_point(|(_, slice)| (slice[slice.len() - 1] as usize) < cycle);
        self.slices.get(part).map_or(self.len, |(start, slice)| {
            start + slice.partition_point(|&index| (index as usize) < cycle)
        })
    }

    fn same(&self, other: &Self) -> bool {
        if self.len != other.len {
            return false;
        }
        let mut pairs = self.slices.iter().zip(&other.slices);
        if self.slices.len() == other.slices.len()
            && pairs.clone().all(|((left, _), (right, _))| left == right)
        {
            if pairs
                .clone()
                .all(|((_, left), (_, right))| std::ptr::eq(*left, *right))
            {
                return true;
            }
            if self.len <= LANES * FILL {
                return pairs.all(|((_, left), (_, right))| left == right);
            }
            pairs.clone().all(|((_, left), (_, right))| {
                left.first() == right.first() && left.last() == right.last()
            }) && self
                .slices
                .par_iter()
                .zip(&other.slices)
                .all(|((_, left), (_, right))| std::ptr::eq(*left, *right) || left == right)
        } else {
            self.slices
                .iter()
                .flat_map(|(_, slice)| slice.iter())
                .eq(other.slices.iter().flat_map(|(_, slice)| slice.iter()))
        }
    }
}

#[derive(Debug)]
struct Run<'a> {
    start: usize,
    source: Source<'a>,
}

impl Run<'_> {
    fn end(&self) -> usize {
        self.start + self.source.len()
    }
}

/// Pushed reads over one cycle map whose spans cover the same records.
struct SharedCycles<'a> {
    cycles: &'a [usize],
    spans: Vec<(usize, usize)>,
    /// The packed cycles' first field.
    at: u32,
}

/// An image under construction; [`Self::finish`] writes its first fields.
pub(super) struct Builder<'a> {
    runs: Vec<Run<'a>>,
    shared: Vec<SharedCycles<'a>>,
    cycles: usize,
    len: usize,
    bytecode_rows: usize,
    pub(super) words: usize,
    pub(super) sheets: usize,
}

impl<'a> Builder<'a> {
    pub(super) fn new(cycles: usize, lift: Vec<F128>, bytecode_rows: usize) -> Self {
        let mut image = Self {
            runs: Vec::new(),
            shared: Vec::new(),
            cycles,
            len: META_FIELDS,
            bytecode_rows,
            words: 0,
            sheets: 0,
        };
        let _ = image.push(Source::Fields(lift.into()));
        image
    }

    /// Appends `source` and returns its first field.
    fn push(&mut self, source: Source<'a>) -> usize {
        let start = self.len;
        let len = source.len();
        if len != 0 {
            self.runs.push(Run { start, source });
            self.len += len;
        }
        start
    }

    fn word(&mut self, word: usize) -> Result<u32, ScheduleError> {
        if word >= MAX_WORDS {
            return Err(shape_error());
        }
        self.words = self.words.max(word + 1);
        narrow(word)
    }

    fn bit(&mut self, col: usize) -> Result<u32, ScheduleError> {
        self.sheets = self.sheets.max(col / SHEET_COLUMNS + 1);
        narrow(col)
    }

    fn native(&mut self, kind: NativeKind, flags: u32) -> Result<F128, ScheduleError> {
        let desc = match kind {
            NativeKind::Word(word) => descriptor(WORD | flags, self.word(word)?, 0),
            NativeKind::Read(NativeRead::Inc) => {
                descriptor(WORD | flags, self.word(TraceLayout::inc_word())?, 0)
            }
            NativeKind::Read(NativeRead::Bit(col)) => descriptor(BIT | flags, self.bit(col)?, 0),
            NativeKind::Affine(affine) => {
                let word = self.word(affine.native_word())?;
                let read = match affine.relation().reads()[0] {
                    Read::Inc => u64::from(self.word(TraceLayout::inc_word())?) << 1,
                    Read::Column(col) => (u64::from(self.bit(col)?) << 1) | 1,
                };
                descriptor(AFFINE | flags, word, read)
            }
            NativeKind::Fetched(field) => {
                let field = match field {
                    Fetched::Imm => 0,
                    Fetched::Branch => 1,
                    Fetched::Advice => 2,
                };
                descriptor(FETCHED | flags, field, 0)
            }
            NativeKind::Position { chunk, one_hot } => descriptor(
                if one_hot { ONE_HOT } else { POSITION } | flags,
                self.bit(usize::from(chunk.start()))?,
                chunk.indicators() as u64,
            ),
        };
        Ok(desc)
    }

    pub(super) fn projection(
        &mut self,
        view: CycleColumnSpec<'a>,
        flags: u32,
    ) -> Result<Option<F128>, ScheduleError> {
        match view {
            CycleColumnSpec::Native { cycles, kind } if cycles == self.cycles => {
                self.native(kind, flags).map(Some)
            }
            CycleColumnSpec::Sparse { cycles, entries } if cycles == self.cycles => {
                let increasing = entries.par_windows(2).all(|pair| pair[0].0 < pair[1].0);
                if !increasing || entries.last().is_some_and(|&(cycle, _)| cycle >= cycles) {
                    return Err(shape_error());
                }
                let len = narrow(entries.len())?;
                let start = self.push(Source::Entries(entries)) as u64;
                let buckets = buckets(bucket_count(cycles, entries.len()), |start| {
                    entries.partition_point(|&(index, _)| index < start)
                });
                let layout = if buckets.is_empty() { 0 } else { BUCKETED };
                let _ = self.push(Source::Fields(buckets.into()));
                Ok(Some(descriptor(SPARSE_WORD | flags | layout, len, start)))
            }
            CycleColumnSpec::Dense(values) if values.len() == self.cycles => Ok(None),
            CycleColumnSpec::Native { .. }
            | CycleColumnSpec::Sparse { .. }
            | CycleColumnSpec::Dense(_) => Err(shape_error()),
        }
    }

    fn sorted_indices(&mut self, indices: CycleList<'a, u32>) -> Result<(u32, u32), ScheduleError> {
        let count = bucket_count(self.cycles, indices.len);
        let layout = if count == 0 { 0 } else { BUCKETED };
        for run in &self.runs {
            if let Source::Indices(previous) = &run.source {
                if previous.same(&indices) {
                    return Ok((narrow(run.start)?, layout));
                }
            }
        }
        let buckets = buckets(count, |start| indices.lower(start));
        let start = narrow(self.push(Source::Indices(indices)))?;
        let _ = self.push(Source::Fields(buckets.into()));
        Ok((start, layout))
    }

    /// The descriptor of `len` weights, from their cycles' and values' first fields.
    fn weighted(
        len: usize,
        cycles: u32,
        values: usize,
        layout: u32,
    ) -> Result<F128, ScheduleError> {
        let values = narrow(values)?;
        let data = u64::from(cycles) | (u64::from(values) << 32);
        Ok(descriptor(WEIGHTED | layout, narrow(len)?, data))
    }

    pub(super) fn weights(
        &mut self,
        weights: &'a SparseCycleColumn,
    ) -> Result<F128, ScheduleError> {
        // The column's constructor keeps its cycles below this domain.
        if weights.domain_len() != self.cycles {
            return Err(shape_error());
        }
        match weights.storage() {
            CycleColumnStorage::Sparse(support) => {
                let indices = CycleList::new(support.segments().map(|(indices, _)| indices));
                let len = indices.len;
                let _ = narrow(len)?;
                let (cycles, layout) = self.sorted_indices(indices)?;
                let values = self.len;
                for (_, fields) in support.segments() {
                    let _ = self.push(Source::Fields(fields.into()));
                }
                Self::weighted(len, cycles, values, layout)
            }
            CycleColumnStorage::Dense(values) => {
                let start = self.push(Source::Fields(values.into()));
                Ok(descriptor(DENSE_WEIGHT, 0, start as u64))
            }
        }
    }

    /// The first field of `spans` (first record and count) of a cycle map,
    /// packed once for every read that names them.
    fn pushed_cycles(
        &mut self,
        cycles: &'a [usize],
        spans: Vec<(usize, usize)>,
    ) -> Result<u32, ScheduleError> {
        let shared = self
            .shared
            .iter()
            .find(|shared| std::ptr::eq(shared.cycles, cycles) && shared.spans == spans);
        if let Some(shared) = shared {
            return Ok(shared.at);
        }
        let slices = spans
            .iter()
            .map(|&(start, len)| cycles.get(start..)?.get(..len))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(shape_error)?;
        let domain = self.cycles;
        let outside = |slice: &&[usize]| {
            slice
                .par_chunks(FILL)
                .any(|chunk| chunk.iter().any(|&cycle| cycle >= domain))
        };
        if slices.iter().any(outside) {
            return Err(shape_error());
        }
        let at = narrow(self.push(Source::Cycles(CycleList::new(slices.into_iter()))))?;
        self.shared.push(SharedCycles { cycles, spans, at });
        Ok(at)
    }

    fn pushed(&mut self, read: &'a PushedRead) -> Result<F128, ScheduleError> {
        let spans: Vec<_> = read
            .spans()
            .map(|(start, weights)| (start, weights.len()))
            .collect();
        let len = spans.iter().map(|&(_, len)| len).sum();
        let cycles = self.pushed_cycles(read.cycles(), spans)?;
        let values = self.len;
        for (_, weights) in read.spans() {
            let _ = self.push(Source::Fields(weights.into()));
        }
        Self::weighted(len, cycles, values, 0)
    }

    fn unit_weights(&mut self, cycles: &'a [usize]) -> Result<F128, ScheduleError> {
        let len = cycles.len();
        let at = self.pushed_cycles(cycles, vec![(0, len)])?;
        Ok(descriptor(UNIT_WEIGHTS, narrow(len)?, u64::from(at)))
    }

    fn weight_endpoint(
        &mut self,
        opening: CycleWeightOpening,
        columns: usize,
    ) -> Result<F128, ScheduleError> {
        let slot = endpoint(opening.column, columns, true)?;
        let scale = self.push(Source::Fields(vec![opening.inverse].into()));
        Ok(descriptor(WEIGHT_ENDPOINT, slot, scale as u64))
    }

    pub(super) fn endpoints(
        &mut self,
        out: &CycleOutputSpec<'a>,
        reads: &[Option<F128>],
        descriptors: &mut Vec<Option<F128>>,
        columns: usize,
        unscaled_addrs: &[Option<u64>],
    ) -> Result<Option<F128>, ScheduleError> {
        if !out.weight_openings.is_empty() && out.weight_openings.len() != out.pushed_reads.len() {
            return Err(shape_error());
        }
        for (i, read) in out.pushed_reads.iter().enumerate() {
            let opening = out.weight_openings.get(i).copied().flatten();
            let entry = match opening {
                Some(opening) if read.spans().any(|(_, weights)| !weights.is_empty()) => {
                    self.weight_endpoint(opening, columns)?
                }
                _ => match unscaled_addrs.get(i).copied().flatten() {
                    Some(addr) => device_weight(addr),
                    None => self.pushed(read)?,
                },
            };
            descriptors.push(Some(entry));
        }
        descriptors.extend_from_slice(reads);
        for &slot in out.scalar_slots {
            descriptors.push(Some(descriptor(
                SOURCE_ENDPOINT,
                endpoint(slot, columns, false)?,
                0,
            )));
        }
        for coverage in out.coverage {
            descriptors.push(Some(self.pushed(coverage)?));
        }
        out.cached_coverage_cycles
            .map(|cycles| self.unit_weights(cycles))
            .transpose()
    }

    /// Appends the projection and endpoint descriptors and the fields that locate them.
    pub(super) fn finish(
        mut self,
        projections: Vec<F128>,
        endpoints: Vec<F128>,
        wire_fields: usize,
    ) -> Image<'a> {
        let mut table = |fields: Vec<F128>| {
            let count = fields.len() as u64;
            packed(self.push(Source::Fields(fields.into())) as u64, count)
        };
        let meta = vec![
            table(projections),
            table(endpoints),
            packed(wire_fields as u64, self.bytecode_rows as u64),
        ];
        self.runs.insert(
            0,
            Run {
                start: 0,
                source: Source::Fields(meta.into()),
            },
        );
        Image {
            runs: self.runs,
            len: self.len,
        }
    }
}

/// The fields of one program's input table.
#[derive(Debug)]
pub(super) struct Image<'a> {
    /// Nonempty and contiguous from field zero.
    runs: Vec<Run<'a>>,
    len: usize,
}

impl Image<'_> {
    pub(super) fn len(&self) -> usize {
        self.len
    }

    /// Writes fields `first..first + out.len()` on the host's threads.
    pub(super) fn fill(&self, first: usize, out: &mut [F128]) -> Result<(), ScheduleError> {
        if first
            .checked_add(out.len())
            .is_none_or(|end| end > self.len)
        {
            return Err(shape_error());
        }
        out.par_chunks_mut(FILL)
            .enumerate()
            .for_each(|(chunk, out)| self.write(first + chunk * FILL, out));
        Ok(())
    }

    fn write(&self, mut at: usize, mut out: &mut [F128]) {
        let first = self.runs.partition_point(|run| run.end() <= at);
        for run in &self.runs[first..] {
            let (fields, rest) = out.split_at_mut(out.len().min(run.end() - at));
            run.source.write(at - run.start, fields);
            at += fields.len();
            out = rest;
            if out.is_empty() {
                break;
            }
        }
    }
}

// keep: (b) packed endpoints must fit the descriptor before any source is appended
#[cfg(test)]
#[test]
fn endpoint_limits() -> Result<(), ScheduleError> {
    let last = (u32::MAX / 2) as usize;
    for weight in [false, true] {
        assert_eq!(
            endpoint(last, last + 1, weight)?,
            u32::MAX - u32::from(!weight)
        );
        assert!(endpoint(last + 1, last + 2, weight).is_err());
        assert!(endpoint(last, last, weight).is_err());
    }
    Ok(())
}
