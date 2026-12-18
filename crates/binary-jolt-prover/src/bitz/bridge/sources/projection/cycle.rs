mod order;
mod ranks;

use self::ranks::{RankGroup, ScaledRanks, SharedRanks};

use self::order::CycleOrder;
#[cfg(test)]
use self::order::CycleView;
use super::EqPoints;
use crate::bitz::bridge::failure;
use crate::bitz::bridge::sources::{Pointers, PushedRead, WeightSpan};
use binary_jolt_arith::family::dyadic_tiles::DyadicTile;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_kernels::router::cycle::CycleSupport;
use binary_jolt_pcs::advise_large_buffer;
use binary_jolt_verifier::bitz::bridge::claims::SourceGather;
use binary_jolt_verifier::bitz::bridge::gather::SourceIndex;
use binary_jolt_verifier::bitz::bridge::weights::{Omega, OmegaTensor, WORD_BITS};
#[cfg(not(target_os = "zkvm"))]
use binary_jolt_verifier::points::equality_table;
use jolt_field::{One, Zero, F128};
use jolt_poly::TensorEqTable;
use jolt_utils::unsafe_allocate_zero_vec;
use jolt_verifier::VerifierError;
use rayon::prelude::*;
#[cfg(all(test, not(target_os = "zkvm")))]
use std::cell::Cell;
use std::ops::Range;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

const TILE_RECORDS: usize = 1024;
// Midpoint of the warm T18 crossover on the reference host. Serial filling saved 35 us
// at 81,900 stored fields, while parallel filling saved 40 us at 114,688.
const INLINE_FIELDS: usize = 96 * 1024;
const FOLD_CACHE_BYTES: usize = 2 << 20;

#[cfg(all(test, not(target_os = "zkvm")))]
thread_local! {
    pub(in crate::bitz::bridge) static TILE_SCRATCH: Cell<usize> = const { Cell::new(0) };
}

/// Stream one dyadic tile in low-bit-first rank order, with two square-root tables.
#[cfg(not(target_os = "zkvm"))]
pub(in crate::bitz::bridge) fn tile_equalities(
    point: &[F128],
) -> Result<impl Iterator<Item = F128>, VerifierError> {
    let (len, weight) = tile_weights(point)?;
    Ok((0..len).map(weight))
}

#[cfg(not(target_os = "zkvm"))]
pub(in crate::bitz::bridge) fn tile_weights(
    point: &[F128],
) -> Result<(usize, impl Fn(usize) -> F128 + Sync), VerifierError> {
    let bits = point.len() / 2;
    let (low, high) = point.split_at(bits);
    let table = |p: &[F128]| equality_table(p).map_err(|e| failure(e.to_string()));
    let low = table(low)?;
    let high = table(high)?;
    #[cfg(test)]
    TILE_SCRATCH.with(|peak| peak.set(peak.get().max(low.capacity() + high.capacity())));
    let mask = low.len() - 1;
    Ok((low.len() * high.len(), move |rank: usize| {
        low[rank & mask] * high[rank >> bits]
    }))
}

fn records_per_job(records: usize) -> usize {
    records
        .div_ceil(2 * rayon::current_num_threads())
        .next_multiple_of(TILE_RECORDS)
        .max(4 * TILE_RECORDS)
}

pub(crate) struct CycleScale {
    pub(crate) source: usize,
    pub(crate) alpha: F128,
}

pub(in crate::bitz::bridge::sources) struct RankRead {
    ranks: Arc<SharedRanks>,
    slot: usize,
    device: OnceLock<Vec<WeightSpan>>,
}

impl RankRead {
    fn weight(&self, record: usize) -> F128 {
        let window = self.ranks.window(record);
        window.coefficients[self.slot] * window.rank.evaluate_index(record - window.start)
    }

    pub(in crate::bitz::bridge::sources) fn cached_spans(&self) -> Option<&Vec<WeightSpan>> {
        self.device.get()
    }

    // The existing device descriptor consumes explicit host slices.
    pub(in crate::bitz::bridge::sources) fn device_spans(&self) -> &[WeightSpan] {
        self.device.get_or_init(|| {
            vec![WeightSpan {
                start: 0,
                weights: (0..self.ranks.live).map(|i| self.weight(i)).collect(),
            }]
        })
    }
}

struct PointUse<'a> {
    point: usize,
    shift: usize,
    windows: Vec<Window<'a>>,
}

enum Coefficients<'a> {
    /// A one-row tensor's folded value, the same on every record of its window.
    Rank(F128),
    Tensor {
        tensor: &'a OmegaTensor,
        folded: Option<Arc<Vec<F128>>>,
    },
}

struct Window<'a> {
    records: Range<usize>,
    gather: usize,
    coefficients: Coefficients<'a>,
}

struct FoldedBits<'a> {
    tensor: &'a OmegaTensor,
    unscaled: Arc<Vec<F128>>,
    scaled: Vec<(F128, Arc<Vec<F128>>)>,
}

#[derive(Default)]
struct BitFolds<'a> {
    tables: Vec<FoldedBits<'a>>,
    bytes: usize,
    /// Contractions run through `fold_and_cache`.
    #[cfg(test)]
    folds: usize,
}

impl<'a> BitFolds<'a> {
    fn position(&self, tensor: &OmegaTensor) -> Option<usize> {
        self.tables.iter().position(|entry| {
            entry.tensor.bits() == tensor.bits() && entry.tensor.table() == tensor.table()
        })
    }

    /// Contracts `tensor`'s table at `r_bit`, without its coefficient, and
    /// caches the result if it fits. Returns the values and any new slot.
    fn fold_and_cache(
        &mut self,
        tensor: &'a OmegaTensor,
        r_bit: &[F128],
    ) -> Result<(Arc<Vec<F128>>, Option<usize>), VerifierError> {
        #[cfg(test)]
        {
            self.folds += 1;
        }
        let mut unscaled = tensor.clone();
        unscaled.coefficient = F128::one();
        let values = Arc::new(unscaled.fold_bits(r_bit)?);
        let bytes = values.capacity() * size_of::<F128>();
        if bytes > FOLD_CACHE_BYTES - self.bytes {
            return Ok((values, None));
        }
        self.bytes += bytes;
        self.tables.push(FoldedBits {
            tensor,
            unscaled: Arc::clone(&values),
            scaled: Vec::new(),
        });
        Ok((values, Some(self.tables.len() - 1)))
    }

    /// The scalar of a one-row tensor. A cached row is reused; otherwise it is
    /// folded once and the scalar returned whether or not the row fits.
    fn rank(&mut self, tensor: &'a OmegaTensor, r_bit: &[F128]) -> Result<F128, VerifierError> {
        if let Some(slot) = self.position(tensor) {
            return Ok(tensor.coefficient * self.tables[slot].unscaled[0]);
        }
        let (values, _) = self.fold_and_cache(tensor, r_bit)?;
        Ok(tensor.coefficient * values[0])
    }

    fn get(
        &mut self,
        tensor: &'a OmegaTensor,
        r_bit: &[F128],
    ) -> Result<Option<Arc<Vec<F128>>>, VerifierError> {
        let slot = if let Some(slot) = self.position(tensor) {
            slot
        } else {
            if tensor.low_records() * size_of::<F128>() > FOLD_CACHE_BYTES - self.bytes {
                return Ok(None);
            }
            let (_, Some(slot)) = self.fold_and_cache(tensor, r_bit)? else {
                return Ok(None);
            };
            slot
        };
        let entry = &mut self.tables[slot];
        if tensor.coefficient == F128::one() {
            return Ok(Some(Arc::clone(&entry.unscaled)));
        }
        if let Some((_, values)) = entry
            .scaled
            .iter()
            .find(|(scale, _)| *scale == tensor.coefficient)
        {
            return Ok(Some(Arc::clone(values)));
        }
        if entry.unscaled.len() * size_of::<F128>() > FOLD_CACHE_BYTES - self.bytes {
            return Ok(None);
        }
        let values = Arc::new(
            entry
                .unscaled
                .iter()
                .map(|value| tensor.coefficient * *value)
                .collect::<Vec<_>>(),
        );
        let bytes = values.capacity() * size_of::<F128>();
        if bytes > FOLD_CACHE_BYTES - self.bytes {
            return Ok(None);
        }
        self.bytes += bytes;
        entry.scaled.push((tensor.coefficient, Arc::clone(&values)));
        Ok(Some(values))
    }
}

impl Window<'_> {
    fn accumulate(
        &self,
        first: usize,
        equality: &[F128],
        output: &mut [F128],
        r_bit: &[F128],
    ) -> Result<(), VerifierError> {
        match &self.coefficients {
            Coefficients::Rank(coefficient) => {
                for (output, &weight) in output.iter_mut().zip(equality) {
                    *output += *coefficient * weight;
                }
            }
            Coefficients::Tensor { tensor, folded } => match folded {
                Some(values) => self.accumulate_tensor(first, equality, output, values),
                None => self.accumulate_tensor(first, equality, output, &tensor.fold_bits(r_bit)?),
            },
        }
        Ok(())
    }

    fn accumulate_tensor(
        &self,
        first: usize,
        equality: &[F128],
        output: &mut [F128],
        low: &[F128],
    ) {
        let base = first - self.records.start;
        for (offset, (output, &weight)) in output.iter_mut().zip(equality).enumerate() {
            *output += low[(base + offset) & (low.len() - 1)] * weight;
        }
    }
}

/// Immutable weights for one challenge-ready class batch. Output vectors retain
/// live records only; certificate callers may request the complete domain.
pub(crate) struct Weights<'a> {
    points: EqPoints<'a>,
    uses: Vec<PointUse<'a>>,
    ranks: Vec<RankGroup>,
    rank_slots: Vec<Option<(usize, usize)>>,
    gathers: usize,
    records: usize,
    r_bit: Vec<F128>,
    /// Records whose weights `push` evaluated.
    #[cfg(test)]
    visits: AtomicUsize,
    /// Order keys read to build restricted views.
    #[cfg(test)]
    touched: AtomicUsize,
    /// Bit folds run while compiling this plan.
    #[cfg(test)]
    folds: usize,
}

pub(in crate::bitz::bridge) enum SharedPoints {
    Membership,
    MembershipAndProduct,
}

impl<'a> Weights<'a> {
    pub(crate) fn new(
        omegas: &[&'a Omega],
        log_records: usize,
        r_bit: &[F128],
    ) -> Result<Self, VerifierError> {
        Self::compile(omegas, log_records, r_bit, Vec::new())
    }

    pub(in crate::bitz::bridge) fn for_gathers(
        shared: SharedPoints,
        gathers: &'a [SourceGather],
        wire: &SourceIndex,
        live: usize,
        log_records: usize,
        r_bit: &[F128],
    ) -> Result<Self, VerifierError> {
        let omegas = gathers.iter().map(|g| &g.omega).collect::<Vec<_>>();
        let ranks = ranks::groups(shared, gathers, wire, live, r_bit)?;
        Self::compile(&omegas, log_records, r_bit, ranks)
    }

    fn compile(
        omegas: &[&'a Omega],
        log_records: usize,
        r_bit: &[F128],
        ranks: Vec<RankGroup>,
    ) -> Result<Self, VerifierError> {
        let records = u32::try_from(log_records)
            .ok()
            .and_then(|log| 1usize.checked_shl(log))
            .ok_or_else(|| failure("record weight domain is too wide"))?;
        if omegas.iter().any(|omega| omega.term_count() != 0) && r_bit.len() != WORD_BITS {
            return Err(failure("word-bit point does not have six coordinates"));
        }
        let mut rank_slots = vec![None; omegas.len()];
        for (group, (slots, _)) in ranks.iter().enumerate() {
            for (slot, &gather) in slots.iter().enumerate() {
                rank_slots[gather] = Some((group, slot));
            }
        }
        let mut plan = Self {
            points: EqPoints::new(),
            ranks,
            rank_slots,
            uses: Vec::new(),
            gathers: omegas.len(),
            records,
            r_bit: r_bit.to_vec(),
            #[cfg(test)]
            visits: AtomicUsize::new(0),
            #[cfg(test)]
            touched: AtomicUsize::new(0),
            #[cfg(test)]
            folds: 0,
        };
        let mut bit_tables = BitFolds::default();
        for (gather, omega) in omegas.iter().enumerate() {
            if !omega.fits(log_records) {
                return Err(failure("a compact weight leaves the record space"));
            }
            if plan.rank_slots[gather].is_some() {
                continue;
            }
            for tensor in omega.table_tensors() {
                let (point, high) = plan.intern(tensor.point(), tensor.low_log())?;
                // A one-row fold is a scalar in the window, so no tile folds it.
                let coefficients = if tensor.low_records() == 1 {
                    Coefficients::Rank(bit_tables.rank(tensor, r_bit)?)
                } else {
                    Coefficients::Tensor {
                        tensor,
                        folded: bit_tables.get(tensor, r_bit)?,
                    }
                };
                plan.uses[point].windows.push(Window {
                    records: tensor.start()..tensor.start() + tensor.low_records() * high,
                    gather,
                    coefficients,
                });
            }
        }
        for usage in &mut plan.uses {
            usage
                .windows
                .sort_by_key(|window| (window.records.start, window.gather));
            if usage.shift == 0 {
                usage.windows.dedup_by(|next, current| {
                    if next.records != current.records || next.gather != current.gather {
                        return false;
                    }
                    match (&next.coefficients, &mut current.coefficients) {
                        (Coefficients::Rank(next), Coefficients::Rank(current)) => {
                            *current += *next;
                            true
                        }
                        _ => false,
                    }
                });
            }
        }
        #[cfg(test)]
        {
            plan.folds = bit_tables.folds;
        }
        Ok(plan)
    }

    fn intern(&mut self, point: &'a [F128], shift: usize) -> Result<(usize, usize), VerifierError> {
        let id = self.points.intern(point)?;
        let size = self.points.len(id);
        if let Some(index) = self
            .uses
            .iter()
            .position(|usage| usage.point == id && usage.shift == shift)
        {
            return Ok((index, size));
        }
        let index = self.uses.len();
        self.uses.push(PointUse {
            point: id,
            shift,
            windows: Vec::new(),
        });
        Ok((index, size))
    }

    fn fill_tile(
        &self,
        start: usize,
        count: usize,
        outputs: &mut [&mut [F128]],
        tile_offset: usize,
        scratch: &mut Vec<F128>,
    ) -> Result<(), VerifierError> {
        let mut equality = [F128::zero(); TILE_RECORDS];
        let equality = equality
            .get_mut(..count)
            .ok_or_else(|| failure("record projection tile exceeds its workspace"))?;
        for usage in &self.uses {
            // A use fixes the window width, so start order is also end order.
            let skip = usage
                .windows
                .partition_point(|window| window.records.end <= start);
            for windows in usage.windows[skip..].chunk_by(|a, b| a.records == b.records) {
                let window = &windows[0];
                let first = start.max(window.records.start);
                let end = (start + count).min(window.records.end);
                if first >= end {
                    break;
                }
                let base = window.records.start;
                let stride = 1 << usage.shift;
                let first_offset = tile_offset + (first - start);
                let end_offset = tile_offset + (end - start);
                if stride == 1 && windows.len() == 1 {
                    if let Coefficients::Rank(coefficient) = window.coefficients {
                        self.points.accumulate_rank(
                            usage.point,
                            first - base,
                            coefficient,
                            &mut outputs[window.gather][first_offset..end_offset],
                        );
                        continue;
                    }
                }
                let weights = if stride == 1 {
                    self.points
                        .range(usage.point, first - base..end - base, scratch)
                } else {
                    let mut record = first;
                    while record < end {
                        let global = record - base;
                        let next = (record + stride - (global & (stride - 1))).min(end);
                        let value = self.points.weight(usage.point, global >> usage.shift);
                        equality[record - first..next - first].fill(value);
                        record = next;
                    }
                    &equality[..end - first]
                };
                for window in windows {
                    let output = &mut outputs[window.gather][first_offset..end_offset];
                    window.accumulate(first, weights, output, &self.r_bit)?;
                }
            }
        }
        Ok(())
    }

    fn fill_tiles(
        &self,
        start: usize,
        count: usize,
        outputs: &mut [&mut [F128]],
    ) -> Result<(), VerifierError> {
        let mut scratch = Vec::new();
        for offset in (0..count).step_by(TILE_RECORDS) {
            self.fill_tile(
                start + offset,
                (count - offset).min(TILE_RECORDS),
                outputs,
                offset,
                &mut scratch,
            )?;
        }
        Ok(())
    }

    pub(in crate::bitz::bridge::sources) fn values(
        &self,
        live: Option<usize>,
    ) -> Result<Vec<F128>, VerifierError> {
        let len = live.unwrap_or(self.records);
        if len > self.records {
            return Err(failure("live prefix exceeds the record domain"));
        }
        let mut weights = vec![F128::zero(); len];
        self.fill(0, &mut weights)?;
        Ok(weights)
    }

    pub(crate) fn fill(&self, start: usize, output: &mut [F128]) -> Result<(), VerifierError> {
        if self.gathers != 1
            || start
                .checked_add(output.len())
                .is_none_or(|end| end > self.records)
        {
            return Err(failure("record projection output shape mismatch"));
        }
        let range_records = records_per_job(output.len());
        output
            .par_chunks_mut(range_records)
            .enumerate()
            .try_for_each(|(range, output)| {
                output.fill(F128::zero());
                self.fill_tiles(start + range * range_records, output.len(), &mut [output])
            })
    }

    #[cfg(test)]
    fn cached_fold_bytes(&self) -> usize {
        let mut seen = Vec::new();
        let mut bytes = 0;
        for usage in &self.uses {
            for window in &usage.windows {
                if let Coefficients::Tensor {
                    folded: Some(values),
                    ..
                } = &window.coefficients
                {
                    let pointer = Arc::as_ptr(values);
                    if !seen.contains(&pointer) {
                        seen.push(pointer);
                        bytes += values.capacity() * size_of::<F128>();
                    }
                }
            }
        }
        bytes
    }

    /// Returns each gather's record weights and each source's sparse cycle support.
    pub(in crate::bitz::bridge) fn push(
        &self,
        pointers: &Pointers,
        tiles: &[DyadicTile<MOpcode>],
        scales: &[Option<CycleScale>],
        sources: usize,
    ) -> Result<(Vec<PushedRead>, Vec<CycleSupport>), VerifierError> {
        if self.gathers != scales.len()
            || pointers.live() > self.records
            || self
                .ranks
                .iter()
                .any(|(_, ranks)| ranks.live != pointers.live())
            || scales.iter().flatten().any(|scale| scale.source >= sources)
        {
            return Err(failure("integer cycle gather output shape mismatch"));
        }
        let storage = tracing::info_span!("bitz.bridge.cycle_weight_storage").entered();
        let mut pushed = (0..self.gathers)
            .map(|gather| PushedRead {
                cycles: Arc::clone(&pointers.cycles),
                factored: self.rank_slots[gather].map(|(group, slot)| RankRead {
                    ranks: Arc::clone(&self.ranks[group].1),
                    slot,
                    device: OnceLock::new(),
                }),
                spans: self
                    .support(gather, pointers.live())
                    .into_iter()
                    .map(|range| {
                        let mut weights = unsafe_allocate_zero_vec(range.len());
                        advise_large_buffer(&mut weights);
                        WeightSpan {
                            start: range.start,
                            weights,
                        }
                    })
                    .collect(),
            })
            .collect::<Vec<_>>();
        drop(storage);
        tracing::info_span!("bitz.bridge.cycle_record_weights")
            .in_scope(|| self.fill_reads(&mut pushed, pointers.live()))?;
        let mut sourced = vec![Vec::new(); sources];
        for (scale, read) in scales.iter().zip(&pushed) {
            if let Some(scale) = scale.as_ref().filter(|s| !s.alpha.is_zero()) {
                sourced[scale.source].push((scale.alpha, read));
            }
        }
        let mut groups: Vec<(Vec<Range<usize>>, Vec<usize>)> = Vec::new();
        for (source, terms) in sourced.iter().enumerate() {
            let support = merge_ranges(
                terms
                    .iter()
                    .flat_map(|(_, read)| {
                        read.spans
                            .iter()
                            .map(WeightSpan::range)
                            .chain(read.factored.as_ref().map(|m| 0..m.ranks.live))
                    })
                    .collect(),
            );
            if support.is_empty() {
                continue;
            }
            if let Some((_, group)) = groups.iter_mut().find(|(covered, _)| *covered == support) {
                group.push(source);
            } else {
                groups.push((support, vec![source]));
            }
        }
        let mut entries = (0..sources)
            .map(|_| CycleSupport::default())
            .collect::<Vec<_>>();
        if !groups.is_empty() {
            let order = tracing::info_span!("bitz.bridge.cycle_record_order")
                .in_scope(|| CycleOrder::from_tiles(&pointers.cycles, tiles))?;
            let _supports = tracing::info_span!("bitz.bridge.cycle_source_supports").entered();
            for (support, group) in groups {
                let view = order.view(&support)?;
                let mut outputs = vec![None; sources];
                let mut spans = Vec::new();
                for (column, &source) in group.iter().enumerate() {
                    outputs[source] = Some(column);
                    for &(alpha, read) in &sourced[source] {
                        if read.factored.is_none() {
                            spans.push((column, alpha, read));
                        }
                    }
                }
                let ranks = self
                    .ranks
                    .iter()
                    .filter_map(|rank| ScaledRanks::new(rank, scales, &outputs))
                    .collect::<Vec<_>>();
                let columns = view.gather(group.len(), |record, sums| {
                    #[cfg(test)]
                    let _ = self
                        .visits
                        .fetch_add(spans.len() + ranks.len(), Ordering::Relaxed);
                    for point in &ranks {
                        point.accumulate(record, sums);
                    }
                    for &(column, alpha, read) in &spans {
                        if let Some(weight) = read.span_weight(record) {
                            sums[column] += alpha * weight;
                        }
                    }
                });
                for (source, column) in group.into_iter().zip(columns) {
                    entries[source] = column;
                }
            }
            #[cfg(test)]
            let _ = self
                .touched
                .fetch_add(order.touched.load(Ordering::Relaxed), Ordering::Relaxed);
        }
        Ok((pushed, entries))
    }

    fn support(&self, gather: usize, live: usize) -> Vec<Range<usize>> {
        merge_ranges(
            self.uses
                .iter()
                .flat_map(|usage| &usage.windows)
                .filter(|window| window.gather == gather && window.records.start < live)
                .map(|window| window.records.start..window.records.end.min(live))
                .collect(),
        )
    }

    fn fill_reads(&self, reads: &mut [PushedRead], live: usize) -> Result<(), VerifierError> {
        // A support boundary changes the set of outputs, but creates no
        // dependency between the records on opposite sides of it.
        let fields = reads
            .iter()
            .flat_map(|read| &read.spans)
            .map(|span| span.weights.len())
            .sum::<usize>();
        let inline = fields <= INLINE_FIELDS;
        let ranges = record_ranges(reads, live);
        let mut cursors = reads
            .iter_mut()
            .map(|read| (read.spans.iter_mut().peekable(), &mut [][..]))
            .collect::<Vec<_>>();
        let chunk = if inline {
            live.max(1)
        } else {
            records_per_job(live)
        };
        let mut jobs = ranges
            .flat_map(|range| {
                (range.start..range.end)
                    .step_by(chunk)
                    .map(move |start| start..range.end.min(start + chunk))
            })
            .filter_map(|range| {
                let mut outputs = Vec::with_capacity(cursors.len());
                for (spans, tail) in &mut cursors {
                    if let Some(span) = spans.next_if(|span| span.start == range.start) {
                        *tail = &mut span.weights;
                    }
                    let count = tail.len().min(range.len());
                    let (head, rest) = std::mem::take(tail).split_at_mut(count);
                    *tail = rest;
                    outputs.push(head);
                }
                outputs
                    .iter()
                    .any(|output| !output.is_empty())
                    .then_some((range, outputs))
            });
        if inline {
            // The spans are freshly zeroed. Keep each range on the caller
            // without a second zeroing pass or a Rayon submission.
            return jobs.try_for_each(|(range, mut outputs)| {
                self.fill_tiles(range.start, range.len(), &mut outputs)
            });
        }
        // Bound the slice descriptors even when sparse supports have many gaps.
        loop {
            let batch = jobs
                .by_ref()
                .take(2 * rayon::current_num_threads())
                .collect::<Vec<_>>();
            if batch.is_empty() {
                return Ok(());
            }
            batch.into_par_iter().try_for_each(|(range, mut outputs)| {
                // Fault fresh pages with a store before the first field addition
                // can map a shared zero page on the worker's read.
                for output in &mut outputs {
                    output.fill(F128::zero());
                }
                self.fill_tiles(range.start, range.len(), &mut outputs)
            })?;
        }
    }
}

fn merge_ranges(mut ranges: Vec<Range<usize>>) -> Vec<Range<usize>> {
    ranges.sort_unstable_by_key(|range| range.start);
    ranges.dedup_by(|next, current| {
        if next.start > current.end {
            return false;
        }
        current.end = current.end.max(next.end);
        true
    });
    ranges
}

impl PushedRead {
    fn span_weight(&self, record: usize) -> Option<F128> {
        if let [span] = self.spans.as_slice() {
            return span.weights.get(record.checked_sub(span.start)?).copied();
        }
        let span = self
            .spans
            .partition_point(|span| span.start <= record)
            .checked_sub(1)?;
        self.spans[span]
            .weights
            .get(record - self.spans[span].start)
            .copied()
    }
}

/// Splits the live prefix wherever the active set of reads changes.
fn record_ranges(reads: &[PushedRead], live: usize) -> impl Iterator<Item = Range<usize>> {
    let mut points = vec![0, live];
    for read in reads.iter().filter_map(|read| read.factored.as_ref()) {
        points.extend(read.ranks.windows.iter().map(|window| window.start));
    }
    for span in reads.iter().flat_map(|read| &read.spans) {
        let range = span.range();
        points.extend([range.start, range.end]);
    }
    points.sort_unstable();
    points.dedup();
    points
        .into_iter()
        .skip(1)
        .scan(0, |start, end| Some(std::mem::replace(start, end)..end))
}

/// The live records' cycles and the reads pushed onto them.
pub(crate) struct EndpointPlan {
    cycles: Arc<Vec<usize>>,
    trace: usize,
    reads: usize,
}

pub(crate) struct CycleEndpoints {
    pub(crate) reads: Vec<F128>,
    pub(crate) coverage: F128,
}

pub(crate) struct EndpointBatch {
    plan: EndpointPlan,
    result: OnceLock<Result<CycleEndpoints, VerifierError>>,
}

impl EndpointBatch {
    pub(crate) fn cycles(&self) -> &[usize] {
        &self.plan.cycles
    }

    pub(crate) fn new(plan: EndpointPlan) -> Self {
        Self {
            plan,
            result: OnceLock::new(),
        }
    }

    pub(in crate::bitz::bridge) fn evaluate(
        &self,
        pushed: &[PushedRead],
        equality: &TensorEqTable<F128>,
    ) -> Result<&CycleEndpoints, &VerifierError> {
        self.result
            .get_or_init(|| self.plan.evaluate(pushed, equality))
            .as_ref()
    }

    pub(crate) fn complete_from_device(
        &self,
        reads: &[F128],
        coverage: F128,
    ) -> Result<(), VerifierError> {
        if reads.len() != self.plan.reads {
            return Err(failure("integer endpoint read count mismatch"));
        }
        self.result
            .set(Ok(CycleEndpoints {
                reads: reads.to_vec(),
                coverage,
            }))
            .map_err(|_| failure("integer endpoint was already completed"))
    }

    pub(crate) fn completed(&self) -> Option<Result<&CycleEndpoints, &VerifierError>> {
        self.result.get().map(Result::as_ref)
    }
}

impl EndpointPlan {
    pub(in crate::bitz::bridge) fn read(
        read: &PushedRead,
        equality: &TensorEqTable<F128>,
    ) -> Result<F128, VerifierError> {
        if read.cycles.iter().any(|&cycle| cycle >= equality.len()) {
            return Err(failure("a pushed read leaves the native trace"));
        }
        let plan = Self {
            cycles: Arc::clone(&read.cycles),
            trace: equality.len(),
            reads: 1,
        };
        Ok(plan.evaluate(std::slice::from_ref(read), equality)?.reads[0])
    }

    pub(crate) fn new(pointers: &Pointers, reads: usize) -> Self {
        Self {
            cycles: Arc::clone(&pointers.cycles),
            trace: pointers.trace,
            reads,
        }
    }

    pub(in crate::bitz::bridge) fn evaluate(
        &self,
        reads: &[PushedRead],
        equality: &TensorEqTable<F128>,
    ) -> Result<CycleEndpoints, VerifierError> {
        if reads.len() != self.reads {
            return Err(failure("integer endpoint read count mismatch"));
        }
        if equality.len() != self.trace {
            return Err(failure("native equality domain mismatch"));
        }
        if reads
            .iter()
            .any(|read| !Arc::ptr_eq(&read.cycles, &self.cycles))
        {
            return Err(failure("integer endpoint read class mismatch"));
        }
        let ranked = ranks::reads_by_point(reads);
        let range_records = records_per_job(self.cycles.len());
        let tasks = record_ranges(reads, self.cycles.len())
            .flat_map(|range| {
                (range.start..range.end)
                    .step_by(range_records)
                    .map(move |start| start..(start + range_records).min(range.end))
            })
            .collect::<Vec<_>>();
        let sums = tasks
            .into_par_iter()
            .map(|range| {
                let active = reads
                    .iter()
                    .enumerate()
                    .filter_map(|(read, weights)| {
                        weights.spans.iter().find_map(|span| {
                            span.local(&range).map(|local| (read, &span.weights[local]))
                        })
                    })
                    .collect::<Vec<_>>();
                let mut sums = vec![F128::zero(); reads.len() + 1];
                let mut contractions = ranked
                    .iter()
                    .map(|(ranks, terms)| (ranks.window(range.start), terms, F128::zero()))
                    .collect::<Vec<_>>();
                for (record, &cycle) in self.cycles[range.clone()].iter().enumerate() {
                    let weight = equality.evaluate_index(cycle);
                    sums[reads.len()] += weight;
                    for (window, _, contraction) in &mut contractions {
                        *contraction += weight
                            * window
                                .rank
                                .evaluate_index(range.start + record - window.start);
                    }
                    for &(read, weights) in &active {
                        sums[read] += weights[record] * weight;
                    }
                }
                for (window, terms, contraction) in contractions {
                    for &(i, slot) in terms {
                        sums[i] += contraction * window.coefficients[slot];
                    }
                }
                sums
            })
            .reduce(
                || vec![F128::zero(); reads.len() + 1],
                |mut left, right| {
                    for (left, right) in left.iter_mut().zip(right) {
                        *left += right;
                    }
                    left
                },
            );
        let coverage = sums[reads.len()];
        Ok(CycleEndpoints {
            reads: sums[..reads.len()].to_vec(),
            coverage,
        })
    }
}

#[cfg(test)]
mod tests;
