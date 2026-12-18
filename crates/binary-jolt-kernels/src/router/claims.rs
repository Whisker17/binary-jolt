//! Claim extraction evaluates trace words and scatters cycle equality weights.

mod buckets;

use buckets::{accumulate_packed_tile, accumulate_rows_tile, MaskBuckets, WordClaim, WordClaimAcc};
use jolt_field::{Accumulator, F128Accumulator, F128};
use jolt_poly::{PointRef, TensorEqTable};
use jolt_utils::unsafe_allocate_zero_vec;
use rayon::prelude::*;
use std::alloc::Layout;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::lift::{RetainedWordLifts, ScaledTable};
use super::shape::RouterError;
use crate::packed::buckets::DigitHistogram;
use crate::packed::scatter::ScatterPlan;
use crate::par::CycleChunks;
use crate::source::{CycleSource, ValidatedTrace};

const ZERO: F128 = F128::from_raw(0);
const WORDS_PER_TILE: usize = 8;
/// Direct per-worker bytecode-row accumulation avoids allocating a full-cycle
/// equality buffer whenever per-worker row tables fit comfortably below the
/// cycle-sized scatter buffer.
const DIRECT_ROW_WEIGHT_LIMIT: usize = 1 << 20;

fn use_direct_rows(bytecode_rows: usize, cycles: usize) -> bool {
    if bytecode_rows <= (1 << 15) {
        return true;
    }
    let workers = rayon::current_num_threads().max(1);
    bytecode_rows <= DIRECT_ROW_WEIGHT_LIMIT && bytecode_rows.saturating_mul(workers) <= cycles / 4
}

// Reuse one histogram per worker while balancing dense and padded chunks.
// Each fetch reserves a distinct chunk. Rayon joins before merging the sums.
fn claim_chunks(next: &AtomicUsize, count: usize) -> impl Iterator<Item = usize> + '_ {
    std::iter::from_fn(move || {
        let chunk = next.fetch_add(1, Ordering::Relaxed);
        (chunk < count).then_some(chunk)
    })
}

fn merge_row_weights(dst: &mut [F128], others: &[Vec<F128>]) {
    if others.is_empty() {
        return;
    }
    if dst.len() <= 4096 {
        for other in others {
            for (l, &r) in dst.iter_mut().zip(other) {
                *l += r;
            }
        }
        return;
    }
    dst.par_chunks_mut(4096)
        .enumerate()
        .for_each(|(chunk, out)| {
            let start = chunk * 4096;
            let end = start + out.len();
            for other in others {
                for (l, &r) in out.iter_mut().zip(&other[start..end]) {
                    *l += r;
                }
            }
        });
}

/// Maximum number of bits in one packed-read mask.
pub const MAX_PACKED_READ_BITS: usize = 7;

/// Listed trace-word claims, all bytecode-word claims, and the equality scatter.
/// Trace claims follow the requested order; bytecode claims follow source order.
/// Each word is evaluated at the retained bit point and the supplied cycle point.
pub struct ClaimsOutput {
    pub trace_words: Vec<F128>,
    pub bytecode_words: Vec<F128>,
    pub row_weights: Vec<F128>,
}

/// A nonempty contiguous mask inside a packed `u64`.
/// Its width is bounded by [`MAX_PACKED_READ_BITS`].
#[derive(Clone, Copy, Debug)]
pub struct PackedReadMask {
    start: usize,
    width: usize,
}

impl PackedReadMask {
    /// Rejects empty masks, widths above [`MAX_PACKED_READ_BITS`], and word crossings.
    pub fn new(start: usize, width: usize) -> Option<Self> {
        (width > 0 && width <= MAX_PACKED_READ_BITS && start < 64 && width <= 64 - start)
            .then_some(Self { start, width })
    }

    fn buckets(self) -> usize {
        1 << self.width
    }

    fn pattern(self, word: u64) -> usize {
        ((word >> self.start) & (self.buckets() - 1) as u64) as usize
    }
}

/// Masks that share one packed-word callback at each original cycle.
/// Split masks at word or backing-sheet boundaries before constructing groups.
pub struct PackedReadGroup<'a> {
    pub masks: &'a [PackedReadMask],
}

/// Functional sources extracted in the equality scatter's existing traversal.
/// `packed_words(group, cycle)` supplies the word for `groups[group]`.
/// The caller puts masks over the same backing word into one group.
pub struct GroupedReads<'a, R, W> {
    pub reads: &'a R,
    pub read_count: usize,
    pub groups: &'a [PackedReadGroup<'a>],
    pub packed_words: &'a W,
}

/// Packed endpoints are group-major, mask-major, then low-bit-first.
/// `reads` preserves the arbitrary functional callback's requested order.
pub struct GroupedClaimsOutput {
    pub output: ClaimsOutput,
    pub reads: Vec<F128>,
    pub packed_bits: Vec<F128>,
    pub equality: TensorEqTable<F128>,
}

struct ReadValues {
    words: Vec<F128>,
    reads: Vec<F128>,
    packed_bits: Vec<F128>,
    row_weights: Option<Vec<F128>>,
}

struct Pass<'a> {
    geometry: CycleChunks,
    equality: TensorEqTable<F128>,
    tables: Vec<WordClaim<'a>>,
}

impl<'a> Pass<'a> {
    fn new<S: CycleSource>(
        trace: &ValidatedTrace<S>,
        lifts: &'a RetainedWordLifts,
        words: &[usize],
        plan: &ScatterPlan<S>,
        r_prime: &[F128],
    ) -> Result<Self, RouterError> {
        let source = trace.source().as_ref();
        let log_t = source.cycles().ilog2() as usize;
        if r_prime.len() != log_t {
            return Err(RouterError::PointLength {
                expected: log_t,
                actual: r_prime.len(),
            });
        }
        for (table, actual, expected) in [
            ("scatter cycles", plan.cycles(), source.cycles()),
            ("scatter rows", plan.bytecode_rows(), source.bytecode_rows()),
        ] {
            if actual != expected {
                return Err(RouterError::TableLength {
                    table,
                    expected,
                    actual,
                });
            }
        }
        let mut tables = Vec::with_capacity(words.len());
        for &word in words {
            if word >= source.trace_words() {
                return Err(RouterError::WordIndex {
                    bank: "trace",
                    index: word,
                    words: source.trace_words(),
                });
            }
            if let Some(table) = lifts.word(word) {
                if table.len() != source.cycles() {
                    return Err(RouterError::TableLength {
                        table: "word lift",
                        expected: source.cycles(),
                        actual: table.len(),
                    });
                }
                tables.push(WordClaim::Retained(table));
            } else if lifts.tile_only.binary_search(&word).is_ok() {
                tables.push(WordClaim::Relift {
                    word,
                    lift: &lifts.lift,
                });
            } else {
                return Err(RouterError::MissingRetainedWord { word });
            }
        }
        let geometry = CycleChunks::new(log_t, 0)?;
        let (_, high) = geometry.split_point(r_prime)?;
        let equality = TensorEqTable::new_with_scaling_and_split(
            &PointRef::low_to_high(r_prime),
            F128::from_raw(1),
            high.len(),
        );
        Ok(Self {
            geometry,
            equality,
            tables,
        })
    }

    #[expect(
        clippy::expect_used,
        reason = "caller checks exact word count and full cycle tables before fixed-width dispatch"
    )]
    fn fixed<const N: usize, S: CycleSource>(
        &self,
        plan: &ScatterPlan<S>,
        weights: &mut [F128],
    ) -> [F128Accumulator; N] {
        let tables = std::array::from_fn::<_, N, _>(|index| {
            self.tables[index].retained().expect("fixed retained word")
        });
        let blocks = self.geometry.chunk_len() / self.geometry.block_len();
        plan.emission_chunks(weights)
            .expect("checked plan and newly sized weights")
            .zip(self.equality.e_out().par_chunks(blocks))
            .map(|((interval, slots, segment), high)| {
                let tables = tables.map(|table| &table[interval.clone()]);
                let mut sums = [F128Accumulator::default(); N];
                for (block, ((slots, &hi), lo)) in slots
                    .chunks_exact(self.equality.e_in().len())
                    .zip(high)
                    .zip(std::iter::repeat(self.equality.e_in()))
                    .enumerate()
                {
                    let base = block * lo.len();
                    for (offset, (&lo, &slot)) in lo.iter().zip(slots).enumerate() {
                        let index = base + offset;
                        let e = lo * hi;
                        segment[usize::from(slot)] = e;
                        for (sum, table) in sums.iter_mut().zip(&tables) {
                            sum.fmadd(e, table[index]);
                        }
                    }
                }
                sums
            })
            .reduce(
                || [F128Accumulator::default(); N],
                |mut left, right| {
                    for (left, right) in left.iter_mut().zip(right) {
                        left.merge(right);
                    }
                    left
                },
            )
    }

    #[expect(
        clippy::expect_used,
        reason = "caller checks exact table and scatter dimensions before emission"
    )]
    fn dynamic<S: CycleSource>(
        &self,
        source: &S,
        plan: &ScatterPlan<S>,
        weights: &mut [F128],
    ) -> Vec<F128> {
        const TILE: usize = 64;
        let new_accs =
            || -> Vec<WordClaimAcc> { self.tables.iter().map(WordClaim::new_acc).collect() };
        let totals = plan
            .emission_chunks(weights)
            .expect("checked plan and newly sized weights")
            .fold(new_accs, |mut accs, (interval, slots, segment)| {
                let block_len = self.equality.e_in().len();
                for (block, slots) in slots.chunks_exact(block_len).enumerate() {
                    let hi = self.equality.e_out()[interval.start / block_len + block];
                    let base = interval.start + block * block_len;
                    for (tile, (lo, slots)) in self
                        .equality
                        .e_in()
                        .chunks(TILE)
                        .zip(slots.chunks(TILE))
                        .enumerate()
                    {
                        let mut equality = [ZERO; TILE];
                        let mut e_sum = ZERO;
                        for ((e, &lo), &slot) in equality.iter_mut().zip(lo).zip(slots) {
                            let v = lo * hi;
                            *e = v;
                            e_sum += v;
                            segment[usize::from(slot)] = v;
                        }
                        let start = base + tile * TILE;
                        for (acc, word) in accs.iter_mut().zip(&self.tables) {
                            word.accumulate(source, start, &equality[..lo.len()], e_sum, acc);
                        }
                    }
                }
                accs
            })
            .reduce(new_accs, |mut left, right| {
                for (l, r) in left.iter_mut().zip(right) {
                    l.merge(r);
                }
                left
            });
        self.tables
            .iter()
            .zip(totals)
            .map(|(word, acc)| word.finish(acc))
            .collect()
    }

    fn dynamic_direct<S: CycleSource>(&self, source: &S) -> (Vec<F128>, Vec<F128>) {
        const TILE: usize = 64;
        let rows = source.bytecode_rows();
        let chunk_len = self.geometry.chunk_len();
        let block_len = self.equality.e_in().len();
        let chunks = source.cycles() / chunk_len;
        let workers = rayon::current_num_threads().min(chunks).max(1);
        let next = AtomicUsize::new(0);
        let mut partials: Vec<(Vec<WordClaimAcc>, Vec<F128>)> = (0..workers)
            .into_par_iter()
            .map(|_| {
                let mut accs: Vec<WordClaimAcc> =
                    self.tables.iter().map(WordClaim::new_acc).collect();
                let mut local_rows = unsafe_allocate_zero_vec(rows);
                for chunk in claim_chunks(&next, chunks) {
                    let interval_start = chunk * chunk_len;
                    let blocks = chunk_len / block_len;
                    for block in 0..blocks {
                        let hi = self.equality.e_out()[interval_start / block_len + block];
                        let base = interval_start + block * block_len;
                        for (tile, lo) in self.equality.e_in().chunks(TILE).enumerate() {
                            let start = base + tile * TILE;
                            let mut equality = [ZERO; TILE];
                            let mut e_sum = ZERO;
                            for (e, &lo) in equality.iter_mut().zip(lo) {
                                let v = lo * hi;
                                *e = v;
                                e_sum += v;
                            }
                            let eq_slice = &equality[..lo.len()];
                            accumulate_rows_tile(source, start, eq_slice, e_sum, &mut local_rows);
                            for (acc, word) in accs.iter_mut().zip(&self.tables) {
                                word.accumulate(source, start, eq_slice, e_sum, acc);
                            }
                        }
                    }
                }
                (accs, local_rows)
            })
            .collect();
        let mut iter = partials.drain(..);
        let (mut totals, mut row_weights) = iter
            .next()
            .unwrap_or_else(|| (Vec::new(), unsafe_allocate_zero_vec(rows)));
        let mut extra_rows = Vec::with_capacity(iter.len());
        for (rw, rr) in iter {
            for (l, r) in totals.iter_mut().zip(rw) {
                l.merge(r);
            }
            extra_rows.push(rr);
        }
        merge_row_weights(&mut row_weights, &extra_rows);
        let words = self
            .tables
            .iter()
            .zip(totals)
            .map(|(word, acc)| word.finish(acc))
            .collect();
        (words, row_weights)
    }

    fn trace<S: CycleSource>(
        &self,
        source: &S,
        plan: &ScatterPlan<S>,
        weights: &mut [F128],
    ) -> Vec<F128> {
        if self.tables.iter().any(|word| word.retained().is_none()) {
            return self.dynamic(source, plan, weights);
        }
        macro_rules! counts {
            ($($count:literal),*) => {
                match self.tables.len() {
                    $($count => self.fixed::<$count, _>(plan, weights).map(Accumulator::reduce).to_vec(),)*
                    _ => self.dynamic(source, plan, weights),
                }
            };
        }
        counts!(0, 1, 2, 3, 4, 5, 6, 7, 8)
    }

    #[expect(
        clippy::expect_used,
        reason = "the pass checks dimensions and constructed masks fix exact histogram domains"
    )]
    fn trace_with_reads<S: CycleSource>(
        &self,
        source: &S,
        plan: &ScatterPlan<S>,
        weights: Option<&mut [F128]>,
        functional: &GroupedReads<
            '_,
            impl Fn(usize, usize) -> F128 + Sync,
            impl Fn(usize, usize) -> u64 + Sync,
        >,
    ) -> Result<ReadValues, RouterError> {
        const TILE: usize = 64;
        let read_count = functional.read_count;
        let words = self.tables.len();
        let _ = Layout::array::<WordClaimAcc>(words)
            .map_err(|_| RouterError::Dimension { variables: words })?;
        let _ =
            Layout::array::<F128Accumulator>(read_count).map_err(|_| RouterError::Dimension {
                variables: read_count,
            })?;
        let mask_count = functional
            .groups
            .iter()
            .try_fold(0usize, |count, group| count.checked_add(group.masks.len()))
            .ok_or(RouterError::Dimension {
                variables: read_count,
            })?;
        let mut bucket_count = 0usize;
        let mut bit_count = 0usize;
        let mut groups = Vec::with_capacity(functional.groups.len());
        for group in functional.groups {
            let mut masks = Vec::with_capacity(group.masks.len());
            for &mask in group.masks {
                let end =
                    bucket_count
                        .checked_add(mask.buckets())
                        .ok_or(RouterError::Dimension {
                            variables: mask_count,
                        })?;
                bit_count = bit_count
                    .checked_add(mask.width)
                    .ok_or(RouterError::Dimension {
                        variables: mask_count,
                    })?;
                masks.push(MaskBuckets {
                    mask,
                    range: bucket_count..end,
                });
                bucket_count = end;
            }
            groups.push(masks);
        }
        let bucket_stride = bucket_count.max(1);
        let _ = Layout::array::<F128>(bucket_stride).map_err(|_| RouterError::Dimension {
            variables: mask_count,
        })?;
        let _ = Layout::array::<F128>(bit_count).map_err(|_| RouterError::Dimension {
            variables: mask_count,
        })?;
        let (word_accs, read_totals, bucket_totals, row_weights) = if let Some(weights) = weights {
            let new_state = || -> (Vec<WordClaimAcc>, Vec<F128Accumulator>, Vec<F128>) {
                (
                    self.tables.iter().map(WordClaim::new_acc).collect(),
                    vec![F128Accumulator::default(); read_count],
                    vec![ZERO; bucket_stride],
                )
            };
            let (word_accs, read_totals, bucket_totals) = plan
                .emission_chunks(weights)
                .expect("checked plan and newly sized weights")
                .fold(
                    new_state,
                    |(mut word_accs, mut read_sums, mut buckets), (interval, slots, segment)| {
                        let block_len = self.equality.e_in().len();
                        for (block, slots) in slots.chunks_exact(block_len).enumerate() {
                            let hi = self.equality.e_out()[interval.start / block_len + block];
                            let base = interval.start + block * block_len;
                            for (tile, (lo, slots)) in self
                                .equality
                                .e_in()
                                .chunks(TILE)
                                .zip(slots.chunks(TILE))
                                .enumerate()
                            {
                                let start = base + tile * TILE;
                                let mut equality = [ZERO; TILE];
                                let mut e_sum = ZERO;
                                for ((e, &lo), &slot) in equality.iter_mut().zip(lo).zip(slots) {
                                    let v = lo * hi;
                                    *e = v;
                                    e_sum += v;
                                    segment[usize::from(slot)] = v;
                                }
                                let eq_slice = &equality[..lo.len()];
                                for (acc, word) in word_accs.iter_mut().zip(&self.tables) {
                                    word.accumulate(source, start, eq_slice, e_sum, acc);
                                }
                                for (read, total) in read_sums.iter_mut().enumerate() {
                                    for (offset, &e) in eq_slice.iter().enumerate() {
                                        total.fmadd(e, (functional.reads)(read, start + offset));
                                    }
                                }
                                accumulate_packed_tile(
                                    start,
                                    eq_slice,
                                    e_sum,
                                    &groups,
                                    functional.packed_words,
                                    &mut buckets,
                                );
                            }
                        }
                        (word_accs, read_sums, buckets)
                    },
                )
                .reduce(new_state, |(mut lw, mut lr, mut lb), (rw, rr, rb)| {
                    for (l, r) in lw.iter_mut().zip(rw) {
                        l.merge(r);
                    }
                    for (l, r) in lr.iter_mut().zip(rr) {
                        l.merge(r);
                    }
                    for (l, r) in lb.iter_mut().zip(rb) {
                        *l += r;
                    }
                    (lw, lr, lb)
                });
            (word_accs, read_totals, bucket_totals, None)
        } else {
            let rows = source.bytecode_rows();
            let chunk_len = self.geometry.chunk_len();
            let block_len = self.equality.e_in().len();
            let chunks = source.cycles() / chunk_len;
            let workers = rayon::current_num_threads().min(chunks).max(1);
            let next = AtomicUsize::new(0);
            let mut partials: Vec<_> = (0..workers)
                .into_par_iter()
                .map(|_| {
                    let mut word_accs: Vec<WordClaimAcc> =
                        self.tables.iter().map(WordClaim::new_acc).collect();
                    let mut read_sums = vec![F128Accumulator::default(); read_count];
                    let mut buckets = vec![ZERO; bucket_stride];
                    let mut local_rows = unsafe_allocate_zero_vec(rows);
                    for chunk in claim_chunks(&next, chunks) {
                        let interval_start = chunk * chunk_len;
                        let blocks = chunk_len / block_len;
                        for block in 0..blocks {
                            let hi = self.equality.e_out()[interval_start / block_len + block];
                            let base = interval_start + block * block_len;
                            for (tile, lo) in self.equality.e_in().chunks(TILE).enumerate() {
                                let start = base + tile * TILE;
                                let mut equality = [ZERO; TILE];
                                let mut e_sum = ZERO;
                                for (e, &lo) in equality.iter_mut().zip(lo) {
                                    let v = lo * hi;
                                    *e = v;
                                    e_sum += v;
                                }
                                let eq_slice = &equality[..lo.len()];
                                accumulate_rows_tile(
                                    source,
                                    start,
                                    eq_slice,
                                    e_sum,
                                    &mut local_rows,
                                );
                                for (acc, word) in word_accs.iter_mut().zip(&self.tables) {
                                    word.accumulate(source, start, eq_slice, e_sum, acc);
                                }
                                for (read, total) in read_sums.iter_mut().enumerate() {
                                    for (offset, &e) in eq_slice.iter().enumerate() {
                                        total.fmadd(e, (functional.reads)(read, start + offset));
                                    }
                                }
                                accumulate_packed_tile(
                                    start,
                                    eq_slice,
                                    e_sum,
                                    &groups,
                                    functional.packed_words,
                                    &mut buckets,
                                );
                            }
                        }
                    }
                    (word_accs, read_sums, buckets, local_rows)
                })
                .collect();
            let mut iter = partials.drain(..);
            let (mut word_accs, mut read_totals, mut bucket_totals, mut row_weights) =
                iter.next().unwrap_or_else(|| {
                    (
                        Vec::new(),
                        vec![F128Accumulator::default(); read_count],
                        vec![ZERO; bucket_stride],
                        unsafe_allocate_zero_vec(rows),
                    )
                });
            let mut extra_rows = Vec::with_capacity(iter.len());
            for (rw, rr, rb, rrows) in iter {
                for (l, r) in word_accs.iter_mut().zip(rw) {
                    l.merge(r);
                }
                for (l, r) in read_totals.iter_mut().zip(rr) {
                    l.merge(r);
                }
                for (l, r) in bucket_totals.iter_mut().zip(rb) {
                    *l += r;
                }
                extra_rows.push(rrows);
            }
            merge_row_weights(&mut row_weights, &extra_rows);
            (word_accs, read_totals, bucket_totals, Some(row_weights))
        };
        let values: Vec<_> = self
            .tables
            .iter()
            .zip(word_accs)
            .map(|(word, acc)| word.finish(acc))
            .collect();
        let reads: Vec<_> = read_totals.into_iter().map(Accumulator::reduce).collect();
        let mut packed_bits = Vec::with_capacity(bit_count);
        for descriptor in groups.iter().flatten() {
            let buckets = &bucket_totals[descriptor.range.clone()];
            for bit in 0..descriptor.mask.width {
                packed_bits.push(
                    DigitHistogram::sum_bit(buckets, descriptor.mask.width, bit)
                        .expect("validated mask width and exact histogram range"),
                );
            }
        }
        Ok(ReadValues {
            words: values,
            reads,
            packed_bits,
            row_weights,
        })
    }

    fn bytecode<S: CycleSource>(
        &self,
        source: &S,
        lifts: &RetainedWordLifts,
        rows: &[F128],
    ) -> Vec<F128> {
        let words = source.bytecode_words();
        let mut values = vec![ZERO; words];
        let scaled = ScaledTable::from_lift(&lifts.lift);
        for base in (0..words).step_by(WORDS_PER_TILE) {
            let count = WORDS_PER_TILE.min(words - base);
            let sums = rows
                .par_chunks(self.geometry.chunk_len())
                .enumerate()
                .map(|(index, rows)| {
                    let mut sums = [F128Accumulator::default(); WORDS_PER_TILE];
                    let start = index * self.geometry.chunk_len();
                    for (offset, &weight) in rows.iter().enumerate() {
                        if weight != ZERO {
                            for (word, sum) in sums[..count].iter_mut().enumerate() {
                                let raw = source.bytecode_word(base + word, start + offset);
                                if raw != 0 {
                                    sum.fmadd(weight, scaled.eval(raw));
                                }
                            }
                        }
                    }
                    sums
                })
                .reduce(
                    || [F128Accumulator::default(); WORDS_PER_TILE],
                    |mut left, right| {
                        for (left, right) in left.iter_mut().zip(right) {
                            left.merge(right);
                        }
                        left
                    },
                );
            for (value, sum) in values[base..base + count].iter_mut().zip(sums) {
                *value = sum.reduce();
            }
        }
        values
    }
}

/// Sum each listed trace word at the cycle point `r_prime`, scatter
/// `eq(r_prime,j)` through `plan`, and sum every bytecode word against the scatter.
/// Checks cycle-point length, listed trace indices, retained table lengths, and
/// the plan's cycle and row dimensions. Each cycle equality is formed once and
/// feeds the trace accumulators and scatter in the same parallel pass.
/// Agreement of the plan, retained lifts and immutable source is required of
/// the caller, not checked. Detection rests on the verifier's final evaluation
/// check against the committed source, with the sum-check's soundness error.
pub fn claims_pass<S: CycleSource>(
    trace: &ValidatedTrace<S>,
    lifts: &RetainedWordLifts,
    words: &[usize],
    plan: &ScatterPlan<S>,
    r_prime: &[F128],
) -> Result<ClaimsOutput, RouterError> {
    let source = trace.source().as_ref();
    let pass = Pass::new(trace, lifts, words, plan, r_prime)?;
    let (trace_words, row_weights) = if use_direct_rows(source.bytecode_rows(), source.cycles()) {
        pass.dynamic_direct(source)
    } else {
        let mut weights = unsafe_allocate_zero_vec(source.cycles());
        let trace_words = pass.trace(source, plan, &mut weights);
        let mut row_weights = unsafe_allocate_zero_vec(source.bytecode_rows());
        plan.apply_buffer(&weights, &mut row_weights)?;
        drop(weights);
        (trace_words, row_weights)
    };
    let bytecode_words = pass.bytecode(source, lifts, &row_weights);
    Ok(ClaimsOutput {
        trace_words,
        bytecode_words,
        row_weights,
    })
}

/// Extracts functional reads with the retained words and native equality scatter.
/// `reads(read, cycle)` supplies each requested source at its original cycle.
/// The values must agree with the authenticated source; this is required of
/// the caller and checked by the verifier's final source evaluation.
/// Each cycle equality is shared by the word, read, and scatter accumulations.
/// Returns the same split equality used by this pass for indexed endpoint reads.
/// With no functional reads, this uses the existing optimized extraction path.
pub fn claims_pass_with_reads<S: CycleSource>(
    trace: &ValidatedTrace<S>,
    lifts: &RetainedWordLifts,
    words: &[usize],
    plan: &ScatterPlan<S>,
    r_prime: &[F128],
    reads: &(impl Fn(usize, usize) -> F128 + Sync),
    read_count: usize,
) -> Result<(ClaimsOutput, Vec<F128>, TensorEqTable<F128>), RouterError> {
    let extracted = claims_pass_with_grouped_reads(
        trace,
        lifts,
        words,
        plan,
        r_prime,
        &GroupedReads {
            reads,
            read_count,
            groups: &[],
            packed_words: &|_, _| 0,
        },
    )?;
    Ok((extracted.output, extracted.reads, extracted.equality))
}

/// Shares one cycle equality with retained words, arbitrary reads, packed masks,
/// and the scatter. Each nonempty packed group loads its word once per cycle.
/// Masks accumulate equality weights by their complete bit pattern, preserving
/// both zero and multibit masks, then sum buckets for each requested bit.
/// The prover must check the immutable backing, packed-word and point identity
/// used to compile each group; this function cannot inspect callback provenance.
/// The verifier authenticates the resulting individual read values against the
/// committed columns, not the grouping identity. Point length and scatter
/// dimensions receive the same validation as [`claims_pass`].
pub fn claims_pass_with_grouped_reads<S: CycleSource>(
    trace: &ValidatedTrace<S>,
    lifts: &RetainedWordLifts,
    words: &[usize],
    plan: &ScatterPlan<S>,
    r_prime: &[F128],
    functional: &GroupedReads<
        '_,
        impl Fn(usize, usize) -> F128 + Sync,
        impl Fn(usize, usize) -> u64 + Sync,
    >,
) -> Result<GroupedClaimsOutput, RouterError> {
    let source = trace.source().as_ref();
    let pass = Pass::new(trace, lifts, words, plan, r_prime)?;
    let no_functional =
        functional.read_count == 0 && functional.groups.iter().all(|group| group.masks.is_empty());
    let direct = use_direct_rows(source.bytecode_rows(), source.cycles());
    let (values, row_weights) = if direct {
        if no_functional {
            let (words, row_weights) = pass.dynamic_direct(source);
            (
                ReadValues {
                    words,
                    reads: Vec::new(),
                    packed_bits: Vec::new(),
                    row_weights: None,
                },
                row_weights,
            )
        } else {
            let mut values = pass.trace_with_reads(source, plan, None, functional)?;
            let row_weights = values
                .row_weights
                .take()
                .unwrap_or_else(|| unsafe_allocate_zero_vec(source.bytecode_rows()));
            (values, row_weights)
        }
    } else {
        let mut weights = unsafe_allocate_zero_vec(source.cycles());
        let values = if no_functional {
            ReadValues {
                words: pass.trace(source, plan, &mut weights),
                reads: Vec::new(),
                packed_bits: Vec::new(),
                row_weights: None,
            }
        } else {
            pass.trace_with_reads(source, plan, Some(&mut weights), functional)?
        };
        let mut row_weights = unsafe_allocate_zero_vec(source.bytecode_rows());
        plan.apply_buffer(&weights, &mut row_weights)?;
        drop(weights);
        (values, row_weights)
    };
    let bytecode_words = pass.bytecode(source, lifts, &row_weights);
    Ok(GroupedClaimsOutput {
        output: ClaimsOutput {
            trace_words: values.words,
            bytecode_words,
            row_weights,
        },
        reads: values.reads,
        packed_bits: values.packed_bits,
        equality: pass.equality,
    })
}

#[cfg(test)]
mod tests {
    use super::{claims_pass_with_reads, RetainedWordLifts, RouterError, ZERO};
    use crate::packed::scatter::ScatterPlan;
    use crate::source::{CycleSource, ValidatedTrace};
    use std::error::Error;
    use std::sync::Arc;

    struct OneCycleTrace;

    impl CycleSource for OneCycleTrace {
        fn cycles(&self) -> usize {
            1
        }
        fn trace_words(&self) -> usize {
            1
        }
        fn trace_word(&self, _word: usize, _cycle: usize) -> u64 {
            0
        }
        fn bytecode_rows(&self) -> usize {
            1
        }
        fn bytecode_words(&self) -> usize {
            0
        }
        fn bytecode_word(&self, _word: usize, _row: usize) -> u64 {
            0
        }
        fn bytecode_index(&self, _cycle: usize) -> usize {
            0
        }
        fn digit_columns(&self) -> usize {
            0
        }
        fn bits(&self, _column: usize) -> usize {
            0
        }
        fn by_row(&self, _column: usize) -> bool {
            false
        }
        fn digit(&self, _column: usize, _cycle: usize) -> Option<usize> {
            None
        }
        fn row_digit(&self, _column: usize, _row: usize) -> Option<usize> {
            None
        }
    }

    // keep: (b) unrepresentable functional read counts must return RouterError::Dimension instead of panicking in Rayon
    #[test]
    fn claims_pass_with_reads_rejects_unrepresentable_read_count() -> Result<(), Box<dyn Error>> {
        let trace = Arc::new(ValidatedTrace::new(Arc::new(OneCycleTrace))?);
        let plan = ScatterPlan::new(Arc::clone(&trace))?;
        let lifts = RetainedWordLifts::lift_columns(&[ZERO; 6], &[&[0_u64]])?;
        let (_, reads, _) =
            claims_pass_with_reads(&trace, &lifts, &[], &plan, &[], &|_, _| ZERO, 1)?;
        assert_eq!(reads, vec![ZERO]);
        let err = claims_pass_with_reads(&trace, &lifts, &[], &plan, &[], &|_, _| ZERO, usize::MAX);
        assert!(matches!(
            err,
            Err(RouterError::Dimension {
                variables: usize::MAX
            })
        ));
        Ok(())
    }
}
