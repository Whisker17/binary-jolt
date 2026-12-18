use super::rounds::{merge_sums, product_points};
use super::{
    missing, sum_messages, ChunkProductCore, ChunkProductError, EqTermState, PackedPairRows,
    WeightState, ZeroAccumulator, ZERO,
};
use crate::error::BinaryJoltKernelError;
use crate::par::CycleChunks;
use crate::round::linear_at_nodes;
use crate::source::PresentGroup;
use jolt_field::{Accumulator, F128Accumulator, F128};
use jolt_kernel_algorithms::lazy_ra::RoundReader;
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::SumcheckError;
use rayon::prelude::*;
use std::ops::Range;

impl ChunkProductCore {
    pub(super) fn terms_round<const D: usize, const N: usize>(
        &mut self,
        round: usize,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let geometry =
            CycleChunks::new(self.log_t, round + 1).map_err(BinaryJoltKernelError::from)?;
        let prefix_pairs = self.suffix.prefix_pairs(round);
        let reduced = self.term_sums::<D, N>(geometry, prefix_pairs)?;
        self.recover_terms::<D, N>(geometry, prefix_pairs, round, &reduced)
    }

    fn term_sums<const D: usize, const N: usize>(
        &mut self,
        geometry: CycleChunks,
        prefix_pairs: usize,
    ) -> Result<Vec<[F128; 8]>, SumcheckError<F128>> {
        const { assert!(N + 2 <= 8) };
        let WeightState::Terms {
            terms,
            scratch,
            zero_row_product,
            ..
        } = &mut self.weight
        else {
            return Err(missing("chunk equality terms"));
        };
        if terms.is_empty() {
            return Ok(Vec::new());
        }
        let chunk_pairs = geometry.chunk_len();
        let packed_rows = PackedPairRows::new::<D>(&self.columns, geometry.len());
        let columns = self
            .columns
            .round_reader(2 * geometry.len(), D)
            .map_err(ChunkProductError::from)
            .map_err(BinaryJoltKernelError::from)?;
        let stride = terms.len() * 8;
        Ok(match terms.len() {
            1 => stack_term_sums::<D, N, 1>(
                &columns,
                packed_rows.as_ref(),
                *zero_row_product,
                terms,
                geometry,
                prefix_pairs,
            ),
            2 => stack_term_sums::<D, N, 2>(
                &columns,
                packed_rows.as_ref(),
                *zero_row_product,
                terms,
                geometry,
                prefix_pairs,
            ),
            5 => stack_term_sums::<D, N, 5>(
                &columns,
                packed_rows.as_ref(),
                *zero_row_product,
                terms,
                geometry,
                prefix_pairs,
            ),
            _ => {
                scratch.truncate(prefix_pairs.div_ceil(chunk_pairs) * stride);
                scratch
                    .par_chunks_mut(stride)
                    .enumerate()
                    .for_each(|(chunk, output)| {
                        let mut q_values = [[ZERO; 8]; 128];
                        let start = chunk * chunk_pairs;
                        let end = (start + chunk_pairs).min(prefix_pairs);
                        let block_len = terms[0].eq.e_in_current_len();
                        // Equality's outer factor is constant on the block, so
                        // reducing tiles separately bounds stack use independently of m.
                        for block_start in (start..end).step_by(block_len) {
                            let rows = (end - block_start).min(block_len);
                            for tile_start in (0..rows).step_by(q_values.len()) {
                                let tile_len = (rows - tile_start).min(q_values.len());
                                let tile = &mut q_values[..tile_len];
                                for (offset, q) in tile.iter_mut().enumerate() {
                                    let mut factors = [[ZERO; 2]; 8];
                                    let mut values = [(ZERO, ZERO); D];
                                    columns
                                        .lo_hi_all(block_start + tile_start + offset, &mut values);
                                    for (factor, (lo, hi)) in factors[..D].iter_mut().zip(values) {
                                        *factor = [lo, lo + hi];
                                    }
                                    let (left, right, groups) = product_points::<N, 8>(&factors, D);
                                    *q = std::array::from_fn(|i| {
                                        if i < N + 2 && groups > 1 {
                                            left[i] * right[i]
                                        } else {
                                            left[i]
                                        }
                                    });
                                }
                                for (term, partial) in
                                    terms.iter().zip(output.as_chunks_mut::<8>().0.iter_mut())
                                {
                                    let weights =
                                        &term.eq.e_in_current()[tile_start..tile_start + tile_len];
                                    let mut inner = [F128Accumulator::default(); 8];
                                    for (q, &weight) in tile.iter().zip(weights) {
                                        for i in 0..N + 2 {
                                            inner[i].fmadd(q[i], weight);
                                        }
                                    }
                                    let outer = term.eq.e_out_current()[block_start / block_len];
                                    let mut total = [F128Accumulator::default(); 8];
                                    for i in 0..N + 2 {
                                        total[i].fmadd(inner[i].reduce(), outer);
                                    }
                                    for (partial, total) in partial.iter_mut().zip(total) {
                                        if block_start == start && tile_start == 0 {
                                            *partial = ZeroAccumulator(total);
                                        } else {
                                            partial.0.merge(total);
                                        }
                                    }
                                }
                            }
                        }
                    });
                (0..terms.len())
                    .map(|index| {
                        let mut sums = [F128Accumulator::default(); 8];
                        for chunk in scratch.chunks_exact(stride) {
                            for (sum, &partial) in
                                sums.iter_mut().zip(&chunk[index * 8..index * 8 + 8])
                            {
                                sum.merge(partial.0);
                            }
                        }
                        sums.map(Accumulator::reduce)
                    })
                    .collect()
            }
        })
    }

    fn recover_terms<const D: usize, const N: usize>(
        &mut self,
        geometry: CycleChunks,
        prefix_pairs: usize,
        round: usize,
        reduced: &[[F128; 8]],
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let WeightState::Terms { terms, .. } = &mut self.weight else {
            return Err(missing("chunk equality terms"));
        };
        let columns = self
            .columns
            .round_reader(2 * geometry.len(), D)
            .map_err(ChunkProductError::from)
            .map_err(BinaryJoltKernelError::from)?;
        for (term, mut sums) in terms.iter_mut().zip(reduced.iter().copied()) {
            let constant = self.suffix.product * term.eq.suffix_weight(prefix_pairs);
            // The suffix contributes to each value of q and has zero leading coefficient.
            sums[0] += constant;
            for node in &mut sums[2..2 + N] {
                *node += constant;
            }
            let _ = term.recover(D, &sums[..2 + N], round, |eq| {
                eq.par_fold_out_in_prefix(
                    prefix_pairs,
                    F128Accumulator::default,
                    |sum, row, _, weight| {
                        let product = (0..D)
                            .map(|column| columns.value(column, 2 * row + 1))
                            .product();
                        sum.fmadd(product, weight);
                    },
                    |_, weight, inner| inner.reduce() * weight,
                    |left, right| left + right,
                ) + constant
            })?;
        }
        Ok(sum_messages(
            D,
            terms.iter().filter_map(|term| term.message.as_ref()),
        ))
    }
}

fn stack_term_sums<const D: usize, const N: usize, const M: usize>(
    columns: &RoundReader<'_, F128, PresentGroup>,
    zero_index_rows: Option<&PackedPairRows<'_>>,
    zero_row_product: F128,
    terms: &[EqTermState],
    geometry: CycleChunks,
    prefix_pairs: usize,
) -> Vec<[F128; 8]> {
    const { assert!(N + 2 <= 8) };
    let chunk_pairs = geometry.chunk_len();
    // A worker waiting for a stolen half runs other tasks above this
    // reduction's splits, so each split holds boxed sums and the chunk work
    // stays out of line.
    let sums = (0..prefix_pairs.div_ceil(chunk_pairs))
        .into_par_iter()
        .map(|chunk| {
            let start = chunk * chunk_pairs;
            let end = (start + chunk_pairs).min(prefix_pairs);
            let mut totals = Box::new([[F128Accumulator::default(); 8]; M]);
            chunk_term_sums::<D, N, M>(
                &mut totals,
                columns,
                zero_index_rows,
                zero_row_product,
                terms,
                start..end,
            );
            totals
        })
        .reduce_with(|mut left, right| {
            for (left, right) in left.iter_mut().zip(right.iter()) {
                *left = merge_sums(*left, right);
            }
            left
        })
        .map_or_else(|| [[F128Accumulator::default(); 8]; M], |sums| *sums);
    sums.into_iter()
        .map(|sum| sum.map(Accumulator::reduce))
        .collect()
}

#[inline(never)]
fn chunk_term_sums<const D: usize, const N: usize, const M: usize>(
    totals: &mut [[F128Accumulator; 8]; M],
    columns: &RoundReader<'_, F128, PresentGroup>,
    zero_index_rows: Option<&PackedPairRows<'_>>,
    zero_row_product: F128,
    terms: &[EqTermState],
    pairs: Range<usize>,
) {
    let block_len = terms[0].eq.e_in_current_len();
    let end = pairs.end;
    for block_start in pairs.step_by(block_len) {
        let mut inner = [[F128Accumulator::default(); 8]; M];
        let mut linear = [[F128Accumulator::default(); 2]; M];
        for offset in 0..(end - block_start).min(block_len) {
            if D > 2
                && zero_index_rows.is_some_and(|rows| {
                    rows.pair(block_start + offset)
                        .iter()
                        .all(|&byte| byte == 0)
                })
            {
                for (term, sums) in terms.iter().zip(&mut linear) {
                    sums[0].fmadd(zero_row_product, term.eq.e_in_current()[offset]);
                }
                continue;
            }
            let mut factors = [[ZERO; 2]; 8];
            let mut values = [(ZERO, ZERO); D];
            columns.lo_hi_all(block_start + offset, &mut values);
            for (factor, (lo, hi)) in factors[..D].iter_mut().zip(values) {
                *factor = [lo, lo + hi];
            }
            if D > 2 && factors[1..D].iter().all(|factor| factor[1] == ZERO) {
                let scale = factors[2..D]
                    .iter()
                    .fold(factors[1][0], |value, factor| value * factor[0]);
                for (term, sums) in terms.iter().zip(&mut linear) {
                    let weight = term.eq.e_in_current()[offset] * scale;
                    sums[0].fmadd(factors[0][0], weight);
                    sums[1].fmadd(factors[0][1], weight);
                }
                continue;
            }
            let (left, right, groups) = product_points::<N, 8>(&factors, D);
            let q: [F128; 8] = std::array::from_fn(|i| {
                if i < N + 2 && groups > 1 {
                    left[i] * right[i]
                } else {
                    left[i]
                }
            });
            for (term, sums) in terms.iter().zip(&mut inner) {
                let weight = term.eq.e_in_current()[offset];
                for i in 0..N + 2 {
                    sums[i].fmadd(q[i], weight);
                }
            }
        }
        let block = block_start / block_len;
        for (((term, total), mut inner), linear) in
            terms.iter().zip(totals.iter_mut()).zip(inner).zip(linear)
        {
            if D > 2 {
                let linear = linear.map(Accumulator::reduce);
                // Linear terms have no degree-D coefficient.
                inner[0].add(linear[0]);
                for (sum, node) in inner[2..2 + N].iter_mut().zip(linear_at_nodes(linear)) {
                    sum.add(node);
                }
            }
            let outer = term.eq.e_out_current()[block];
            for i in 0..N + 2 {
                total[i].fmadd(inner[i].reduce(), outer);
            }
        }
    }
}
