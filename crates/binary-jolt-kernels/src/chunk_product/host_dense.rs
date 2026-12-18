use super::rounds::{factor_quadratic, merge_sums, nodes, product_points};
use super::{
    ChunkRound, ConstantProductSuffix, DenseProductSums, DenseWeight, PackedPairRows,
    MAX_RAM_CHUNKS, TERM_LANES, ZERO,
};
use crate::fold::{DenseFoldError, DenseFoldPlan};
use crate::par::{CycleChunks, ParError};
use crate::round::{bind_pair, linear_at_nodes, quadratic_at_nodes};
use crate::source::PresentGroup;
use jolt_field::{Accumulator, F128Accumulator, F128};
use jolt_kernel_algorithms::lazy_ra::{LazyFoldedRa, LazyRaError, RoundReader};
use rayon::prelude::*;
use thiserror::Error;

#[derive(Debug, Error)]
pub(super) enum DenseWeightError {
    #[error(transparent)]
    Chunks(#[from] ParError),
    #[error(transparent)]
    Fold(#[from] DenseFoldError),
    #[error(transparent)]
    LazyRa(#[from] LazyRaError),
}

impl DenseWeight {
    pub(super) fn round<const D: usize, const N: usize>(
        &mut self,
        columns: &LazyFoldedRa<F128, PresentGroup>,
        suffix: &ConstantProductSuffix,
        log_t: usize,
        request: &ChunkRound,
    ) -> Result<DenseProductSums, DenseWeightError> {
        let table = &mut self.table;
        let geometry = CycleChunks::new(log_t, request.round() + 1)?;
        let pairs = geometry.len();
        let prefix_pairs = suffix.prefix_pairs(request.round());
        let chunk_pairs = if pairs <= 1 << 16 {
            pairs.min(1024)
        } else {
            geometry.chunk_len()
        };
        let packed_rows = if D > 2 {
            PackedPairRows::new::<D>(columns, pairs)
        } else {
            None
        };
        let columns = columns.round_reader(2 * pairs, D)?;
        let stride = chunk_pairs * if request.bind().is_some() { 4 } else { 2 };
        let fold = request
            .bind()
            .map(|challenge| {
                DenseFoldPlan::new(table.len(), stride, stride, 1).map(|plan| (plan, challenge))
            })
            .transpose()?;
        let sums = table
            .par_chunks_exact_mut(stride)
            .enumerate()
            .map(|(chunk, input)| {
                if let Some((plan, challenge)) = fold {
                    plan.bind_chunk(input, |low, high| bind_pair(low, high, challenge))?;
                }
                let mut sums = DenseRoundChunk::<N>::default();
                let start = chunk * chunk_pairs;
                let input = input[..chunk_pairs * 2].as_chunks::<2>().0;
                let cut = prefix_pairs.saturating_sub(start).min(input.len());
                let (head, tail) = input.split_at(cut);
                for (offset, input) in head.iter().enumerate() {
                    sums.accumulate_pair::<D>(
                        &columns,
                        packed_rows.as_ref(),
                        start + offset,
                        [input[0], input[0] + input[1]],
                    );
                }
                let mut sum = [ZERO; 2];
                for input in tail {
                    sum[0] += input[0];
                    sum[1] += input[1];
                }
                Ok::<_, DenseFoldError>(sums.finish().with_suffix::<N>(suffix.product, sum))
            })
            .try_reduce(DenseSums::default, |a, b| Ok(DenseSums::merge(a, b)))?;
        if let Some((plan, _)) = fold {
            plan.compact(table)?;
        }
        Ok(sums.finish::<D, N>())
    }
}

struct ConstantHighRun {
    digits: [u8; MAX_RAM_CHUNKS],
    product: F128,
    // Slot 1 (degree D+1) is neither accumulated nor flushed: the product degree is at most 3 < D+1.
    nodes: [F128Accumulator; 9],
    quadratic: [F128Accumulator; 3],
}
#[derive(Default)]
struct DenseRoundChunk<const N: usize> {
    sums: DenseSums,
    run: Option<ConstantHighRun>,
}

impl<const N: usize> DenseRoundChunk<N> {
    #[inline]
    fn accumulate_pair<const D: usize>(
        &mut self,
        columns: &RoundReader<'_, F128, PresentGroup>,
        packed_rows: Option<&PackedPairRows<'_>>,
        row: usize,
        weight: [F128; 2],
    ) {
        const { assert!(N + 2 <= 9) };
        // Uniform high digits survive low-first binds. The remaining weight
        // and two RA factors are cubic, below the ambient degree D+1 >= 4.
        if let Some(high) = packed_rows.and_then(|rows| rows.constant_high::<D>(row)) {
            if self
                .run
                .as_ref()
                .is_some_and(|run| run.digits[..high.len()] != *high)
            {
                self.flush();
            }
            let run = self.run.get_or_insert_with(|| {
                let mut digits = [0; MAX_RAM_CHUNKS];
                digits[..high.len()].copy_from_slice(high);
                let product = (3..D).fold(columns.value(2, 2 * row), |product, column| {
                    product * columns.value(column, 2 * row)
                });
                ConstantHighRun {
                    digits,
                    product,
                    nodes: [F128Accumulator::default(); 9],
                    quadratic: [F128Accumulator::default(); 3],
                }
            });
            let values = [columns.lo_hi(0, row), columns.lo_hi(1, row)];
            let low = [values[0].0, values[0].0 + values[0].1];
            if values[1].0 == values[1].1 {
                let quadratic = factor_quadratic(weight, low);
                for (sum, coefficient) in run.quadratic.iter_mut().zip(quadratic) {
                    sum.fmadd(coefficient, values[1].0);
                }
                return;
            }
            let factors = [weight, low, [values[1].0, values[1].0 + values[1].1]];
            let (left, right, _) = product_points::<N, 9>(&factors, 3);
            run.nodes[0].fmadd(left[0], right[0]);
            for i in 2..2 + N {
                run.nodes[i].fmadd(left[i], right[i]);
            }
            return;
        }
        self.flush();
        let mut factors = [[ZERO; 2]; 9];
        factors[0] = weight;
        let mut values = [(ZERO, ZERO); D];
        columns.lo_hi_all(row, &mut values);
        for (factor, (lo, hi)) in factors[1..=D].iter_mut().zip(values) {
            *factor = [lo, lo + hi];
        }
        self.sums.accumulate_product::<D, N>(&factors);
    }

    fn flush(&mut self) {
        if let Some(run) = self.run.take() {
            self.sums.nodes[0].fmadd(run.nodes[0].reduce(), run.product);
            for i in 2..2 + N {
                self.sums.nodes[i].fmadd(run.nodes[i].reduce(), run.product);
            }
            for (sum, quadratic) in self.sums.quadratic.iter_mut().zip(run.quadratic) {
                sum.fmadd(quadratic.reduce(), run.product);
            }
        }
    }

    fn finish(mut self) -> DenseSums {
        self.flush();
        self.sums
    }
}

/// Node sums `[p(0), leading coefficient, p(2), ..]` through [`TERM_LANES`]
/// slots, the walk's widest bytecode product.
#[derive(Default)]
pub(super) struct DenseSums {
    pub(super) nodes: [F128Accumulator; TERM_LANES],
    pub(super) quadratic: [F128Accumulator; 3],
}

impl DenseSums {
    pub(super) fn with_suffix<const N: usize>(
        mut self,
        product: F128,
        [low, high]: [F128; 2],
    ) -> Self {
        // Only the weight varies on the suffix, so it contributes no leading term.
        if low != ZERO || high != ZERO {
            let constant = product * low;
            self.nodes[0].add(constant);
            if N != 0 {
                let slope = product * (low + high);
                let values = nodes::<N>(
                    constant,
                    constant + slope,
                    linear_at_nodes([constant, slope]),
                );
                for (sum, node) in self.nodes[2..2 + N].iter_mut().zip(values) {
                    sum.add(node);
                }
            }
        }
        self
    }

    #[inline(always)]
    fn accumulate_product<const D: usize, const N: usize>(&mut self, factors: &[[F128; 2]; 9]) {
        if D == 1 {
            self.nodes[0].fmadd(factors[0][0], factors[1][0]);
            self.nodes[1].fmadd(factors[0][1], factors[1][1]);
            return;
        }
        // Constant upper factors leave a quadratic; accumulate its coefficients
        // once per chunk instead of multiplying it separately at every node.
        if factors[2..=D].iter().all(|factor| factor[1] == ZERO) {
            let scale = factors[3..=D]
                .iter()
                .fold(factors[2][0], |value, factor| value * factor[0]);
            let q = factor_quadratic(factors[0], factors[1]);
            for (sum, coefficient) in self.quadratic.iter_mut().zip(q) {
                sum.fmadd(coefficient, scale);
            }
            return;
        }
        let (left, right, groups) = product_points::<N, 9>(factors, D + 1);
        for i in 0..N + 2 {
            if groups == 1 {
                self.nodes[i].add(left[i]);
            } else {
                self.nodes[i].fmadd(left[i], right[i]);
            }
        }
    }

    pub(super) fn merge(mut self, right: Self) -> Self {
        self.nodes = merge_sums(self.nodes, &right.nodes);
        for (left, right) in self.quadratic.iter_mut().zip(right.quadratic) {
            left.merge(right);
        }
        self
    }

    pub(super) fn finish<const D: usize, const N: usize>(self) -> DenseProductSums {
        const { assert!(N + 2 <= TERM_LANES) };
        let mut values = self.nodes.map(Accumulator::reduce);
        if D > 1 {
            let q = self.quadratic.map(Accumulator::reduce);
            // Slot 1 is the degree-D+1 coefficient, absent from these quadratics.
            values[0] += q[0];
            let at_nodes = nodes::<N>(q[0], q[0] + q[1] + q[2], quadratic_at_nodes(q));
            for (value, node) in values[2..2 + N].iter_mut().zip(at_nodes) {
                *value += node;
            }
        }
        values
    }
}
