use super::packed::PackedG;
use super::{ReductionError, ReductionFinish, ReductionRound, BITS_LEGS};
use crate::fold::{DenseFoldError, DenseFoldPlan};
use crate::par::CycleChunks;
use crate::round::bind_pair;
use binary_jolt_arith::BitsRow;
use jolt_field::{Accumulator, F128Accumulator, F128};
use jolt_utils::unsafe_allocate_zero_vec;
use rayon::prelude::*;

const ZERO: F128 = F128::from_raw(0);
pub(super) const STREAMED_BINDS: usize = 2;

#[derive(Clone, Copy)]
struct TableLeg<'a> {
    slot: usize,
    inner: &'a [F128],
    outer: &'a [F128],
}

pub(super) struct CpuReductionTables {
    tables: Vec<Vec<F128>>,
    partials: Vec<F128Accumulator>,
    pending: Option<DenseFoldPlan>,
    rounds: usize,
}

impl CpuReductionTables {
    pub(super) fn check(tables: &[Vec<F128>]) -> Result<usize, ReductionError> {
        let length = tables.first().map_or(0, Vec::len);
        for (table, values) in tables.iter().enumerate() {
            if !values.len().is_power_of_two() || values.len() != length {
                return Err(ReductionError::TableLength {
                    table,
                    actual: values.len(),
                    expected: Some(length),
                });
            }
        }
        if length == 0 {
            return Err(ReductionError::TableLength {
                table: 0,
                actual: 0,
                expected: None,
            });
        }
        Ok(length)
    }

    pub(super) fn new(
        tables: Vec<Vec<F128>>,
        rounds: usize,
        legs: usize,
    ) -> Result<Self, ReductionError> {
        let mut storage = Self::empty(tables[0].len(), rounds, legs)?;
        storage.tables = tables;
        Ok(storage)
    }

    pub(super) fn empty(length: usize, rounds: usize, legs: usize) -> Result<Self, ReductionError> {
        let chunks = length
            / CycleChunks::new(rounds, 0)
                .map_err(|_| ReductionError::TableLength {
                    table: 0,
                    actual: length,
                    expected: None,
                })?
                .chunk_len();
        Ok(Self {
            tables: Vec::new(),
            partials: vec![F128Accumulator::default(); chunks * legs],
            pending: None,
            rounds,
        })
    }

    pub(super) fn table(&self, table: usize) -> &[F128] {
        &self.tables[table]
    }

    pub(super) fn finish(&mut self, request: &ReductionFinish) -> Vec<F128> {
        let bind = request.bind();
        let values = self
            .tables
            .iter()
            .map(|table| bind_pair(table[0], table[1], bind))
            .collect();
        self.tables = Vec::new();
        self.partials = Vec::new();
        values
    }

    pub(super) fn round(
        &mut self,
        request: &ReductionRound<'_>,
    ) -> Result<Vec<F128>, DenseFoldError> {
        let round = request.round();
        let length = request.length();
        let chunk = match self.pending {
            Some(plan) => plan.output_prefix() / 2,
            None => CycleChunks::new(self.rounds, round).map_or(length, CycleChunks::chunk_len),
        };
        let count = length / chunk;
        let tables = request.tables();
        let legs = request.legs();
        let leg_count = legs.len();
        let table_legs = Self::table_legs(request);
        let fold = if let Some(bind) = request.bind() {
            let stride = self.pending.map_or(2 * chunk, DenseFoldPlan::chunk_stride);
            Some((
                DenseFoldPlan::new(self.tables[0].len(), stride, 2 * chunk, 1)?,
                bind,
            ))
        } else {
            None
        };
        let stride = fold.map_or(chunk, |(plan, _)| plan.chunk_stride());
        let mut columns: Vec<_> = self
            .tables
            .iter_mut()
            .map(|table| table.chunks_exact_mut(stride))
            .collect();
        let mut views = Vec::with_capacity(count * tables);
        for _ in 0..count {
            for column in &mut columns {
                views.extend(column.next());
            }
        }
        let bind_chunk = |values: &mut [F128]| {
            if let Some((plan, bind)) = fold {
                crate::simd::fold(&mut values[..plan.active_prefix()], bind);
            }
        };
        if legs.is_empty() {
            views.par_iter_mut().for_each(|values| bind_chunk(values));
        } else {
            views
                .par_chunks_mut(tables)
                .zip(self.partials[..count * leg_count].par_chunks_mut(leg_count))
                .enumerate()
                .for_each(|(index, (views, partials))| {
                    for values in views.iter_mut() {
                        bind_chunk(values);
                    }
                    Self::accumulate_chunk(views, &table_legs, partials, index, chunk);
                });
        }
        drop(views);
        if let Some((plan, _)) = fold {
            // Low-first binds halve the inner equality block along with the
            // active prefix. Keep the stride until only short prefixes remain.
            if count > 1 && chunk > 32 {
                self.pending = Some(plan);
            } else {
                for table in &mut self.tables {
                    plan.compact(table)?;
                }
                self.pending = None;
            }
        }
        Ok(Self::sum_partials(
            &self.partials[..count * leg_count],
            leg_count,
        ))
    }

    pub(super) fn generate_bits_moments(
        request: &ReductionRound<'_>,
        source: &PackedG,
        rows: &[BitsRow],
    ) -> (Vec<F128>, [(F128, F128); BITS_LEGS]) {
        let legs = request.legs();
        // Both Bits legs span the same cycle cube and use the same split.
        let block_len = 2 * legs[0].inner().len();
        let blocks = request.length() / block_len;
        let totals = (0..blocks)
            .into_par_iter()
            .fold(
                || [[F128Accumulator::default(); 3]; BITS_LEGS],
                |mut totals, block| {
                    let mut tile = [[ZERO; 256]; BITS_LEGS];
                    let mut inner_acc = [[F128Accumulator::default(); 3]; BITS_LEGS];
                    for sub in (0..block_len).step_by(256) {
                        let len = (block_len - sub).min(256);
                        source.tile(rows, block * block_len + sub, len, &mut tile);
                        for ((values, leg), acc) in tile.iter().zip(legs).zip(&mut inner_acc) {
                            Self::sum_one_moments_into(
                                &values[..len],
                                &leg.inner()[sub / 2..sub / 2 + len / 2],
                                acc,
                            );
                        }
                    }
                    for ((total, acc), leg) in totals.iter_mut().zip(inner_acc).zip(legs) {
                        let outer = leg.outer()[block];
                        for (sum, term) in total.iter_mut().zip(acc) {
                            sum.fmadd(outer, term.reduce());
                        }
                    }
                    totals
                },
            )
            .reduce(
                || [[F128Accumulator::default(); 3]; BITS_LEGS],
                |mut left, right| {
                    for (a, b) in left.iter_mut().flatten().zip(right.into_iter().flatten()) {
                        a.merge(b);
                    }
                    left
                },
            );
        let mut round0 = Vec::with_capacity(BITS_LEGS);
        let round1 = std::array::from_fn(|slot| {
            let [m0, m1, m2] = totals[slot].map(Accumulator::reduce);
            round0.push(m0 + legs[slot].point()[1] * m2);
            (m1, m2)
        });
        (round0, round1)
    }

    pub(super) fn generate_bits(
        &mut self,
        request: &ReductionRound<'_>,
        source: &PackedG,
        rows: &[BitsRow],
        r0: F128,
        r1: F128,
    ) -> Vec<F128> {
        let length = request.length();
        let chunk =
            CycleChunks::new(self.rounds, request.round()).map_or(length, CycleChunks::chunk_len);
        let count = length / chunk;
        let table_legs = Self::table_legs(request);
        let partials = &mut self.partials[..count * BITS_LEGS];
        let mut left = unsafe_allocate_zero_vec(length);
        let mut right = unsafe_allocate_zero_vec(length);
        let both = r0 * r1;
        left.par_chunks_mut(chunk)
            .zip(right.par_chunks_mut(chunk))
            .zip(partials.par_chunks_mut(BITS_LEGS))
            .enumerate()
            .for_each(|(index, ((left, right), partials))| {
                let mut tile = [[ZERO; 256]; BITS_LEGS];
                for (i, (l, r)) in left.chunks_mut(64).zip(right.chunks_mut(64)).enumerate() {
                    let start = 4 * (index * chunk + i * 64);
                    source.tile(rows, start, 4 * l.len(), &mut tile);
                    for (values, output) in tile.iter().zip([l, r]) {
                        for (dst, &[a, b, c, d]) in output.iter_mut().zip(values.as_chunks::<4>().0)
                        {
                            if a == b && a == c && a == d {
                                *dst = a;
                                continue;
                            }
                            let ab = a + b;
                            let mut acc = F128Accumulator::default();
                            acc.fmadd(r0, ab);
                            acc.fmadd(r1, a + c);
                            acc.fmadd(both, ab + c + d);
                            *dst = a + acc.reduce();
                        }
                    }
                }
                Self::accumulate_chunk(&[left, right], &table_legs, partials, index, chunk);
            });
        self.tables = vec![left, right];
        Self::sum_partials(partials, BITS_LEGS)
    }

    fn table_legs<'a>(request: &ReductionRound<'a>) -> Vec<Vec<TableLeg<'a>>> {
        let legs = request.legs();
        (0..request.tables())
            .map(|table| {
                legs.iter()
                    .enumerate()
                    .filter(|(_, leg)| leg.table() == table)
                    .map(|(slot, leg)| TableLeg {
                        slot,
                        inner: leg.inner(),
                        outer: leg.outer(),
                    })
                    .collect()
            })
            .collect()
    }

    fn sum_partials(partials: &[F128Accumulator], leg_count: usize) -> Vec<F128> {
        (0..leg_count)
            .map(|index| {
                let mut sum = F128Accumulator::default();
                for chunk in partials.chunks_exact(leg_count) {
                    sum.merge(chunk[index]);
                }
                sum.reduce()
            })
            .collect()
    }

    fn accumulate_chunk(
        views: &[&mut [F128]],
        table_legs: &[Vec<TableLeg<'_>>],
        partials: &mut [F128Accumulator],
        index: usize,
        chunk: usize,
    ) {
        let mut total = [F128Accumulator::default(); 8];
        for (values, legs) in views.iter().zip(table_legs) {
            let Some(first) = legs.first() else {
                continue;
            };
            let block_len = 2 * first.inner.len();
            let first_block = index * (chunk / block_len);
            for (block, output) in values[..chunk].chunks_exact(block_len).enumerate() {
                match legs.as_slice() {
                    [leg] => {
                        let sum = Self::sum_one(output, leg.inner);
                        total[leg.slot].fmadd(leg.outer[first_block + block], sum.reduce());
                    }
                    [first, second] => {
                        let [a, b] = Self::sum_two(output, first.inner, second.inner);
                        total[first.slot].fmadd(first.outer[first_block + block], a.reduce());
                        total[second.slot].fmadd(second.outer[first_block + block], b.reduce());
                    }
                    _ => {
                        let sums = Self::sum_many(output, legs);
                        for (leg, sum) in legs.iter().zip(sums) {
                            total[leg.slot].fmadd(leg.outer[first_block + block], sum.reduce());
                        }
                    }
                }
            }
        }
        let leg_count = partials.len();
        partials.copy_from_slice(&total[..leg_count]);
    }

    #[inline]
    fn sum_one_moments_into(output: &[F128], inner: &[F128], acc: &mut [F128Accumulator; 3]) {
        for (&[a, b, c, d], &[e0, e1]) in output
            .as_chunks::<4>()
            .0
            .iter()
            .zip(inner.as_chunks::<2>().0)
        {
            if a == b && a == c && a == d {
                continue;
            }
            let w = e0 + e1;
            let ab = a + b;
            acc[0].fmadd(w, ab);
            acc[1].fmadd(w, a + c);
            acc[2].fmadd(w, ab + c + d);
        }
    }

    #[inline]
    fn sum_one(output: &[F128], inner: &[F128]) -> F128Accumulator {
        let mut sum = F128Accumulator::default();
        #[cfg(all(target_arch = "x86_64", not(feature = "binary-mul-count")))]
        if let Some([value]) = crate::simd::delta_sums(output, [inner]) {
            sum.add(value);
            return sum;
        }
        let (groups, tail) = output.as_chunks::<8>();
        let (weights, rest) = inner.as_chunks::<4>();
        if !groups.is_empty() {
            let mut lanes = [F128Accumulator::default(); 4];
            for (values, weights) in groups.iter().zip(weights) {
                for i in 0..4 {
                    lanes[i].fmadd(weights[i], values[2 * i] + values[2 * i + 1]);
                }
            }
            for lane in lanes {
                sum.merge(lane);
            }
        }
        for (&[a, b], &eq) in tail.as_chunks::<2>().0.iter().zip(rest) {
            sum.fmadd(eq, a + b);
        }
        sum
    }

    #[inline]
    fn sum_two(output: &[F128], first: &[F128], second: &[F128]) -> [F128Accumulator; 2] {
        let mut a = F128Accumulator::default();
        let mut b = F128Accumulator::default();
        #[cfg(all(target_arch = "x86_64", not(feature = "binary-mul-count")))]
        if let Some([x, y]) = crate::simd::delta_sums(output, [first, second]) {
            a.add(x);
            b.add(y);
            return [a, b];
        }
        for ((&[lo, hi], &first), &second) in
            output.as_chunks::<2>().0.iter().zip(first).zip(second)
        {
            let delta = lo + hi;
            a.fmadd(first, delta);
            b.fmadd(second, delta);
        }
        [a, b]
    }

    #[inline]
    fn sum_many(output: &[F128], legs: &[TableLeg<'_>]) -> [F128Accumulator; 8] {
        let mut sums = [F128Accumulator::default(); 8];
        for (pair, values) in output.as_chunks::<2>().0.iter().enumerate() {
            let delta = values[0] + values[1];
            for (leg, sum) in legs.iter().zip(&mut sums) {
                sum.fmadd(leg.inner[pair], delta);
            }
        }
        sums
    }
}
