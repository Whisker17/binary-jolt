use super::{
    add_evals, fold_row,
    leaves::WordBank,
    pattern::PatternRows,
    sparse::{constant_evals, ColumnWeights, SparseColumns},
    Endpoint, MaterializedLayer, ProductTreeError, RoundSums, ONE, ZERO,
};
use crate::fold::DenseFoldPlan;
use crate::round::bind_pair;
use crate::round::eq::{bind_eq, eq_table, split_eq};
use jolt_field::{Field, F128};
use jolt_poly::GruenSplitEqPolynomial;
use rayon::prelude::*;

/// A product layer over materialized child tables, entry `(p, h)` at
/// `A p + h`, so a round's pair `(2k, 2k + 1)` is one run of `2A` values.
pub(super) struct DenseLayer {
    values: Vec<F128>,
    // Between compactions only the output prefix of each tile is live.
    folded: Option<DenseFoldPlan>,
    arity: usize,
    eq: Option<GruenSplitEqPolynomial<F128>>,
}

impl DenseLayer {
    pub(super) fn new(
        values: Vec<F128>,
        arity: usize,
        point: &[F128],
    ) -> Result<Self, ProductTreeError> {
        if Self::len(arity, point.len())? != values.len() {
            return Err(ProductTreeError::TableShape { vars: point.len() });
        }
        let eq = if point.is_empty() {
            None
        } else {
            Some(split_eq(point, None)?)
        };
        Ok(Self {
            values,
            folded: None,
            arity,
            eq,
        })
    }

    fn len(arity: usize, vars: usize) -> Result<usize, ProductTreeError> {
        u32::try_from(vars)
            .ok()
            .and_then(|vars| 1usize.checked_shl(vars))
            .and_then(|entries| entries.checked_mul(arity))
            .ok_or(ProductTreeError::TableShape { vars })
    }

    /// Constructs the bank in low-variable-first order. At a crossover each
    /// task accumulates its first dense message from the rows it generates.
    pub(super) fn from_rows(
        arity: usize,
        point: &[F128],
        endpoint: Option<Endpoint>,
        rows: &PatternRows<'_, '_>,
    ) -> Result<(Self, [F128; 4]), ProductTreeError> {
        if arity == 2 {
            Self::from_rows_of::<2>(
                point,
                endpoint,
                |row| rows.pair_of(row),
                |row| rows.row_of(row),
            )
        } else {
            Self::from_rows_of::<4>(
                point,
                endpoint,
                |row| rows.pair_of(row),
                |row| rows.row_of(row),
            )
        }
    }

    fn from_rows_of<const A: usize>(
        point: &[F128],
        endpoint: Option<Endpoint>,
        pair_of: impl Fn(usize) -> [[F128; A]; 2] + Sync,
        row_of: impl Fn(usize) -> [F128; A] + Sync,
    ) -> Result<(Self, [F128; 4]), ProductTreeError> {
        let _span = tracing::info_span!("bitz.product_tree_dense", sparse = false).entered();
        let mut layer = Self::new(F128::zeroed_vec(Self::len(A, point.len())?), A, point)?;
        let evals = if let Some(endpoint) = endpoint {
            let eq = layer.eq.as_ref().ok_or(ProductTreeError::Bound)?;
            let message = DenseMessage::new(eq, endpoint);
            let stride = message.stride(2 * A, layer.values.len());
            layer
                .values
                .par_chunks_exact_mut(stride)
                .enumerate()
                .map(|(tile, values)| {
                    let first_row = tile * (stride / A);
                    message.tile_of::<A>(tile, stride / (2 * A), |pair, sums, weight| {
                        let [low, high] = pair_of(first_row + 2 * pair);
                        sums.add_pair_of::<A>(weight, low, high, message.endpoint);
                        let out = pair * 2 * A;
                        values[out..out + A].copy_from_slice(&low);
                        values[out + A..out + 2 * A].copy_from_slice(&high);
                    })
                })
                .reduce(|| [ZERO; 4], add_evals)
        } else {
            let stride = layer.values.len().min(A << FOLD_PAIRS_LOG);
            layer
                .values
                .par_chunks_exact_mut(stride)
                .enumerate()
                .for_each(|(tile, values)| {
                    let first_row = tile * (stride / A);
                    for (i, slot) in values.as_chunks_mut::<A>().0.iter_mut().enumerate() {
                        *slot = row_of(first_row + i);
                    }
                });
            [ZERO; 4]
        };
        Ok((layer, evals))
    }

    /// The round's sums without the bound equality prefix.
    pub(super) fn round(&self, endpoint: Endpoint) -> Result<[F128; 4], ProductTreeError> {
        if self.arity == 2 {
            self.round_of::<2>(endpoint)
        } else {
            self.round_of::<4>(endpoint)
        }
    }

    fn round_of<const A: usize>(&self, endpoint: Endpoint) -> Result<[F128; 4], ProductTreeError> {
        let _span = tracing::info_span!("bitz.product_tree_dense", sparse = false).entered();
        let eq = self
            .eq
            .as_ref()
            .filter(|_| self.values.len() > A)
            .ok_or(ProductTreeError::Bound)?;
        let message = DenseMessage::new(eq, endpoint);
        let (stride, prefix) = Self::tiles(self.folded, 2 * A * message.inner.len());
        let pairs = prefix / (2 * A);
        Ok(self
            .values
            .par_chunks_exact(stride)
            .enumerate()
            .map(|(tile, values)| {
                message.tile_of::<A>(tile, pairs, |pair, sums, weight| {
                    let rows = values.as_chunks::<A>().0;
                    sums.add_pair_of(weight, rows[2 * pair], rows[2 * pair + 1], message.endpoint);
                })
            })
            .reduce(|| [ZERO; 4], add_evals))
    }

    fn tiles(folded: Option<DenseFoldPlan>, initial: usize) -> (usize, usize) {
        folded.map_or((initial, initial), |plan| {
            (plan.chunk_stride(), plan.output_prefix())
        })
    }

    /// Binds the low variable in place. When a next endpoint is requested,
    /// each task evaluates the next message before compacting its prefix.
    pub(super) fn bind(
        &mut self,
        challenge: F128,
        endpoint: Option<Endpoint>,
    ) -> Result<[F128; 4], ProductTreeError> {
        if self.arity == 2 {
            self.bind_of::<2>(challenge, endpoint)
        } else {
            self.bind_of::<4>(challenge, endpoint)
        }
    }

    fn bind_of<const A: usize>(
        &mut self,
        challenge: F128,
        endpoint: Option<Endpoint>,
    ) -> Result<[F128; 4], ProductTreeError> {
        let _span = tracing::info_span!("bitz.product_tree_dense", sparse = false).entered();
        let storage = self.values.len();
        let len = self.folded.map_or(storage, DenseFoldPlan::output_len);
        let eq = self.eq.as_mut().ok_or(ProductTreeError::Bound)?;
        if len <= A || (endpoint.is_some() && len <= 2 * A) {
            return Err(ProductTreeError::Bound);
        }
        let shape = |_| ProductTreeError::TableShape {
            vars: (len / A).trailing_zeros() as usize,
        };
        bind_eq(eq, challenge)?;
        let message = endpoint.map(|ep| DenseMessage::new(eq, ep));
        let initial = message.as_ref().map_or_else(
            || len.min((2 * A) << FOLD_PAIRS_LOG),
            |message| message.stride(4 * A, len),
        );
        let (stride, prefix) = Self::tiles(self.folded, initial);
        let plan = DenseFoldPlan::new(storage, stride, prefix, A).map_err(shape)?;
        let evals = if let Some(message) = message {
            self.values
                .par_chunks_exact_mut(plan.chunk_stride())
                .enumerate()
                .map(|(tile, chunk)| {
                    message.tile_of::<A>(tile, prefix / (4 * A), |pair, sums, weight| {
                        let start = pair * 4 * A;
                        let out = start / 2;
                        let slice = &chunk[start..start + 4 * A];
                        if slice
                            .as_chunks::<A>()
                            .0
                            .iter()
                            .all(|row| row[1..].iter().all(|&v| v == ONE))
                        {
                            let fold = |a, b| {
                                if a == b {
                                    a
                                } else {
                                    bind_pair(a, b, challenge)
                                }
                            };
                            let low = fold(slice[0], slice[A]);
                            let high = fold(slice[2 * A], slice[3 * A]);
                            chunk[out..out + 2 * A].fill(ONE);
                            chunk[out] = low;
                            chunk[out + A] = high;
                            sums.add_linear::<A>(weight, low, high, message.endpoint);
                            return;
                        }
                        let rows = slice.as_chunks::<A>().0;
                        let low = fold_row(rows[0], rows[1], challenge);
                        let high = fold_row(rows[2], rows[3], challenge);
                        // Both pairs are fully read before this tile writes its prefix.
                        chunk[out..out + A].copy_from_slice(&low);
                        chunk[out + A..out + 2 * A].copy_from_slice(&high);
                        sums.add_pair_of::<A>(weight, low, high, message.endpoint);
                    })
                })
                .reduce(|| [ZERO; 4], add_evals)
        } else {
            self.values
                .par_chunks_exact_mut(plan.chunk_stride())
                .try_for_each(|chunk| plan.bind_field_chunk::<A>(&mut chunk[..prefix], challenge))
                .map_err(shape)?;
            [ZERO; 4]
        };
        // Only fused folds size tiles for the next equality block. Keep
        // those prefixes until a task has at most 64 pairs left.
        if endpoint.is_none() || plan.chunks() <= 2 || plan.output_prefix() <= 128 * A {
            plan.compact(&mut self.values).map_err(shape)?;
            self.folded = None;
        } else {
            self.folded = Some(plan);
        }
        Ok(evals)
    }

    pub(super) fn children(&self) -> Result<Vec<F128>, ProductTreeError> {
        if self.values.len() == self.arity {
            Ok(self.values.clone())
        } else {
            Err(ProductTreeError::Bound)
        }
    }
}

impl WordBank {
    pub(super) fn round(
        &self,
        point: &[F128],
        endpoint: Endpoint,
    ) -> Result<[F128; 4], ProductTreeError> {
        let _span = tracing::info_span!("bitz.product_tree_dense", sparse = false).entered();
        let eq = split_eq(point, None)?;
        let mut message = DenseMessage::new(&eq, endpoint);
        let stride = message.stride(2, self.words.len());
        let half = (1 << self.column_log) / 2;
        let mut outer;
        // If the high column bit selects whole tiles, merge its outer
        // weights and visit just the first copy of each repeated group.
        if stride <= half && self.groups.iter().any(|g| g.repeated) {
            outer = message.outer.to_vec();
            let blocks = half / (2 * message.inner.len());
            for (group, info) in outer.chunks_exact_mut(2 * blocks).zip(&self.groups) {
                if info.repeated {
                    let (lo, hi) = group.split_at_mut(blocks);
                    crate::simd::xor_assign(lo, hi);
                }
            }
            message.outer = &outer;
        }
        Ok((0..self.words.len() / stride)
            .into_par_iter()
            .map(|tile| {
                let start = tile * stride;
                if stride <= half {
                    let group = &self.groups[start >> self.column_log];
                    if start & half != 0 && group.repeated {
                        return [ZERO; 4];
                    }
                    if start % (2 * half) >= group.columns {
                        // Each complete inner equality block has mass one.
                        let blocks = stride / (2 * message.inner.len());
                        let weights = &message.outer[tile * blocks..][..blocks];
                        return constant_evals(4, weights.iter().copied().sum());
                    }
                }
                message.tile_of::<4>(tile, stride / 2, |pair, sums, weight| {
                    let row = tile * stride + 2 * pair;
                    sums.add_pair_of(weight, self.children(row), self.children(row + 1), endpoint);
                })
            })
            .reduce(|| [ZERO; 4], add_evals))
    }

    pub(super) fn bind(
        &self,
        challenge: F128,
        point: &[F128],
        endpoint: Option<Endpoint>,
    ) -> Result<(MaterializedLayer, [F128; 4]), ProductTreeError> {
        let fold = |row: usize| {
            let low = self.children(2 * row);
            let high = self.children(2 * row + 1);
            if low == high {
                return low;
            }
            fold_row(low, high, challenge)
        };
        let pair = |row| [fold(row), fold(row + 1)];
        // Sparse folds parallelize over groups rather than over column tiles.
        if self.groups.len() >= rayon::current_num_threads()
            && self.groups.iter().filter(|g| g.repeated).count() * 4 >= self.groups.len()
        {
            let column_log = self.column_log as usize - 1;
            let columns = ColumnWeights::new(eq_table(&point[1..column_log], None), true);
            let groups = eq_table(&point[column_log..], None);
            let ranges = self
                .groups
                .iter()
                .map(|g| (0..g.columns.div_ceil(2), g.repeated));
            let (layer, evals) = SparseColumns::from_rows_of::<4>(
                (columns, groups),
                column_log,
                ranges,
                pair,
                fold,
                endpoint,
            );
            return Ok((MaterializedLayer::Sparse(layer), evals));
        }
        let (layer, evals) = DenseLayer::from_rows_of::<4>(point, endpoint, pair, fold)?;
        Ok((MaterializedLayer::Dense(layer), evals))
    }
}

struct DenseMessage<'a> {
    inner: &'a [F128],
    outer: &'a [F128],
    endpoint: Endpoint,
}

impl<'a> DenseMessage<'a> {
    fn new(eq: &'a GruenSplitEqPolynomial<F128>, endpoint: Endpoint) -> Self {
        Self {
            inner: eq.e_in_current(),
            outer: eq.e_out_current(),
            endpoint,
        }
    }

    fn stride(&self, lanes: usize, len: usize) -> usize {
        let block = lanes * self.inner.len();
        len.min(block.max(lanes << FOLD_PAIRS_LOG))
    }

    fn tile_of<const A: usize>(
        &self,
        tile: usize,
        pairs: usize,
        mut add_pair: impl FnMut(usize, &mut RoundSums, F128),
    ) -> [F128; 4] {
        let inner_len = self.inner.len();
        let blocks = pairs / inner_len;
        let mut evals = [ZERO; 4];
        for (block, &outer) in self.outer[tile * blocks..][..blocks].iter().enumerate() {
            let base = block * inner_len;
            let mut sums = RoundSums::default();
            for (offset, &weight) in self.inner.iter().enumerate() {
                add_pair(base + offset, &mut sums, weight);
            }
            evals = add_evals(evals, sums.scaled_of::<A>(outer));
        }
        evals
    }
}

/// A parallel task covers at least this many pairs when the layer has enough
/// rows, and may cover more to keep each inner equality block in one task.
const FOLD_PAIRS_LOG: u32 = 12;

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "fixed valid layer shapes")]
mod tests {
    use super::{DenseFoldPlan, DenseLayer, Endpoint, FOLD_PAIRS_LOG};
    use jolt_field::F128;

    /// The in-place bind equals the textbook fold `low + rho (low + high)`
    /// for tables of one block and of many.
    #[test]
    fn bind_matches_the_allocating_fold() {
        for (arity, vars) in [
            (2, 3),
            (4, 1),
            (2, FOLD_PAIRS_LOG + 3),
            (4, FOLD_PAIRS_LOG + 2),
        ] {
            let len = arity << vars;
            let values = (0..len as u128)
                .map(|i| F128::from_raw(i.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 7))
                .collect::<Vec<_>>();
            let point = vec![F128::from_raw(3); vars as usize];
            let challenge = F128::from_raw(0x1234_5678);
            let expected = values
                .chunks_exact(2 * arity)
                .flat_map(|pair| {
                    let (low, high) = pair.split_at(arity);
                    low.iter()
                        .zip(high)
                        .map(|(&low, &high)| low + challenge * (low + high))
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let endpoints = [None, (vars > 1).then_some(Endpoint::Zero)];
            for endpoint in endpoints {
                let mut layer = DenseLayer::new(values.clone(), arity, &point).unwrap();
                let _ = layer.bind(challenge, endpoint).unwrap();
                assert_eq!(layer.values, expected, "arity {arity}, {vars} variables");
            }
        }
    }

    #[test]
    fn compaction_keeps_block_order() {
        let mut values = (0..64u128).map(F128::from_raw).collect::<Vec<_>>();
        DenseFoldPlan::new(values.len(), 8, 8, 1)
            .unwrap()
            .compact(&mut values)
            .unwrap();
        let expected = (0..8u128)
            .flat_map(|block| (0..4).map(move |i| F128::from_raw(8 * block + i)))
            .collect::<Vec<_>>();
        assert_eq!(values, expected);
    }
}
