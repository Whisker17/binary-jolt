use super::{bind_pair, CycleFill, RegistersError, ZERO};
use crate::fold::{fold_adjacent_lanes, DenseFoldError, DenseFoldPlan};
use crate::par::piece_len;
use crate::round::eq::{bind_eq, eq_round};
use crate::router::cycle::SparseCycleColumn;
use jolt_field::{Accumulator, F128Accumulator, F128};
use jolt_poly::{GruenSplitEqPolynomial, UnivariatePoly};
use jolt_sumcheck::SumcheckError;
use jolt_utils::unsafe_allocate_zero_vec;
use rayon::prelude::*;

impl CycleFill {
    fn fill_pair_rows(&self, chunk: usize, rows: &mut [[F128; 3]]) {
        self.fill::<true, _>(chunk, rows, |target, row| *target = row);
    }

    fn fill_pair_rows_bound(&self, chunk: usize, challenge: F128, output: &mut [[F128; 3]]) {
        let start = chunk * self.chunk_len;
        let mut value = self.checkpoints[chunk][0];
        let mut increments = self
            .pair
            .as_ref()
            .map_or(&[][..], |pair| pair.increments_from(start));
        for (pair, target) in output.iter_mut().enumerate() {
            let cycle = start + 2 * pair;
            let low = self.next_row::<true>(cycle, &mut value, &mut increments);
            let high = self.next_row::<true>(cycle + 1, &mut value, &mut increments);
            *target = [
                bind_pair([low[0], high[0]], challenge),
                bind_pair([low[1], high[1]], challenge),
                bind_pair([low[2], high[2]], challenge),
            ];
        }
    }
}

// The first message and bind refill chunks, so the first retained table is half-size.
pub(super) enum PairCycleRows {
    Refill(Box<CycleFill>),
    Bound(Vec<F128>),
}

impl PairCycleRows {
    fn bind(&mut self, challenge: F128) -> Result<(), DenseFoldError> {
        let bind = |lo, hi| bind_pair([lo, hi], challenge);
        match self {
            Self::Refill(fill) => {
                let stride = 3 * fill.chunk_len;
                let plan = DenseFoldPlan::new(stride, stride, stride, 3)?;
                let count = fill.checkpoints.len();
                let mut rows = unsafe_allocate_zero_vec(count * plan.output_len());
                rows.par_chunks_mut(plan.output_len())
                    .with_min_len(piece_len(count))
                    .enumerate()
                    .for_each(|(chunk, output)| {
                        fill.fill_pair_rows_bound(chunk, challenge, output.as_chunks_mut::<3>().0);
                    });
                *self = Self::Bound(rows);
                Ok(())
            }
            Self::Bound(rows) => fold_adjacent_lanes::<3, _>(rows, bind),
        }
    }

    pub(super) fn finish(&self, challenge: F128) -> [F128; 2] {
        let unbound = match self {
            Self::Refill(fill) => {
                let mut rows = [[ZERO; 3]; 2];
                fill.fill_pair_rows(0, &mut rows);
                rows
            }
            Self::Bound(rows) => {
                let (rows, _) = rows.as_chunks::<3>();
                [rows[0], rows[1]]
            }
        };
        let [[s0, v0, _], [s1, v1, _]] = unbound;
        [
            bind_pair([s0, s1], challenge),
            bind_pair([v0, v1], challenge),
        ]
    }
}

pub(super) struct PairCycle {
    pub(super) eq: GruenSplitEqPolynomial<F128>,
    pub(super) rows: PairCycleRows,
    pub(super) pair: SparseCycleColumn,
}

impl PairCycle {
    pub(super) fn bind(&mut self, challenge: F128) -> Result<(), RegistersError> {
        self.rows.bind(challenge)?;
        self.pair.bind(challenge)?;
        bind_eq(&mut self.eq, challenge)?;
        Ok(())
    }

    pub(super) fn message(
        &self,
        previous: F128,
        round: usize,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let eq = eq_round(&self.eq)?;
        let singular = eq.linear_evals().1 == ZERO;
        let low = self.eq.e_in_current();
        let high = self.eq.e_out_current();
        let merge = |left: [F128; 4], right: [F128; 4]| std::array::from_fn(|i| left[i] + right[i]);
        let chunk_sums = |first: usize, rows: &[[F128; 3]]| {
            high[first..]
                .iter()
                .zip(rows.chunks_exact(2 * low.len()))
                .enumerate()
                .map(|(block, (&outer, rows))| {
                    let mut sums = [F128Accumulator::default(); 4];
                    let start = (first + block) * low.len();
                    let (pairs, _) = rows.as_chunks::<2>();
                    for (&weight, &[[s0, v0, _], [s1, v1, _]]) in low.iter().zip(pairs) {
                        sums[0].fmadd(weight, s0 * v0);
                        sums[1].fmadd(weight, (s0 + s1) * (v0 + v1));
                        if singular {
                            sums[3].fmadd(weight, s1 * v1);
                        }
                    }
                    for (pair, [p0, p1]) in self.pair.pairs_in(start..start + low.len()) {
                        let offset = pair - start;
                        let weight = low[offset];
                        let [[_, v0, h0], [_, v1, h1]] = pairs[offset];
                        let dv = v0 + v1;
                        let dp = p0 + p1;
                        let dh = h0 + h1;
                        let top = dp * dh;
                        sums[0].fmadd(weight, v0 * (p0 * h0));
                        sums[1].fmadd(weight, v0 * top + dv * (p0 * dh + dp * h0));
                        sums[2].fmadd(weight, dv * top);
                        if singular {
                            sums[3].fmadd(weight, v1 * (p1 * h1));
                        }
                    }
                    sums.map(|sum| outer * sum.reduce())
                })
                .fold([ZERO; 4], merge)
        };
        let totals = match &self.rows {
            PairCycleRows::Refill(fill) => {
                let count = fill.checkpoints.len();
                let blocks = fill.chunk_len / (2 * low.len());
                (0..count)
                    .into_par_iter()
                    .with_min_len(piece_len(count))
                    .map_init(
                        || vec![[ZERO; 3]; fill.chunk_len],
                        |rows, chunk| {
                            fill.fill_pair_rows(chunk, rows);
                            chunk_sums(chunk * blocks, rows)
                        },
                    )
                    .reduce(|| [ZERO; 4], merge)
            }
            PairCycleRows::Bound(rows) => rows
                .as_chunks::<3>()
                .0
                .par_chunks_exact(2 * low.len())
                .enumerate()
                .map(|(block, rows)| chunk_sums(block, rows))
                .reduce(|| [ZERO; 4], merge),
        };
        let [constant, quadratic, cubic, at_one] = totals;
        let one = eq
            .recover_q_one(constant, previous, || at_one)
            .map_err(|actual| SumcheckError::RoundCheckFailed {
                round,
                expected: previous,
                actual,
            })?;
        Ok(eq.gruen_mul(&[
            constant,
            constant + one + quadratic + cubic,
            quadratic,
            cubic,
        ]))
    }
}
