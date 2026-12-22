use super::{
    add_evals, dense::DenseLayer, fold_row, pattern::PatternRows, Endpoint, ProductTreeError,
    RoundSums, ONE, ZERO,
};
use jolt_field::{Field, F128};
use rayon::prelude::*;
use std::ops::Range;

/// Each bind merges adjacent columns. A block that overlaps the nonzero
/// support stays explicit, including its padding at either boundary.
pub(super) fn project_columns(columns: &Range<usize>, bound: usize) -> Range<usize> {
    if columns.is_empty() {
        0..0
    } else {
        (columns.start >> bound)..columns.end.div_ceil(1 << bound)
    }
}

fn bind_column_weights(weights: &mut Vec<F128>) {
    let half = weights.len() / 2;
    if half > 0 {
        for pair in 0..half {
            weights[pair] = weights[2 * pair] + weights[2 * pair + 1];
        }
        weights.truncate(half);
    }
}

/// Groups with equal column halves omit the high bit until its round.
/// Summing its two equality weights also works at Boolean coordinates.
#[derive(Default)]
pub(super) struct ColumnWeights {
    full: Vec<F128>,
    half: Vec<F128>,
}

impl ColumnWeights {
    pub(super) fn new(full: Vec<F128>, repeated: bool) -> Self {
        let half = if repeated {
            let (lo, hi) = full.split_at(full.len() / 2);
            lo.par_iter().zip(hi).map(|(&a, &b)| a + b).collect()
        } else {
            Vec::new()
        };
        Self { full, half }
    }

    pub(super) fn bind(&mut self) {
        bind_column_weights(&mut self.full);
        bind_column_weights(&mut self.half);
    }

    pub(super) fn get(&self, repeated: bool) -> &[F128] {
        if repeated {
            &self.half
        } else {
            &self.full
        }
    }

    pub(super) fn prefixes(&self) -> [ColumnPrefix; 2] {
        [ColumnPrefix::new(&self.full), ColumnPrefix::new(&self.half)]
    }
}

pub(super) fn constant_evals(arity: usize, weight: F128) -> [F128; 4] {
    if arity == 2 {
        [weight, ZERO, ZERO, ZERO]
    } else {
        [weight, ZERO, weight, weight]
    }
}

/// The sum of all column equality weights is one. The prefix table gives
/// the mass inside or outside an interval with two reads, even at Boolean points.
pub(super) struct ColumnPrefix {
    prefix: Vec<F128>,
}

impl ColumnPrefix {
    pub(super) fn new(weights: &[F128]) -> Self {
        let mut prefix = Vec::with_capacity(weights.len() + 1);
        prefix.push(ZERO);
        let mut sum = ZERO;
        for &weight in weights {
            sum += weight;
            prefix.push(sum);
        }
        Self { prefix }
    }

    #[inline(always)]
    pub(super) fn inside(&self, range: &Range<usize>) -> F128 {
        self.prefix[range.start] + self.prefix[range.end]
    }

    #[inline(always)]
    pub(super) fn outside(&self, range: &Range<usize>) -> F128 {
        ONE + self.inside(range)
    }
}

/// Sparse column bank across all remaining column variables. Within each
/// distinct half, omitted columns have ONE in every lane. Odd boundary
/// pairs synthesize the implicit ONE sibling on either side.
/// Once the last column variable binds (`column_log == 0`), the one remaining
/// row per group resumes in [`DenseLayer`].
pub(super) struct SparseColumns {
    arity: usize,
    column_log: usize,
    groups: Vec<ColumnGroup>,
    column_weights: ColumnWeights,
    group_weights: Vec<F128>,
}

struct ColumnGroup {
    repeated: bool,
    first: usize,
    values: Vec<F128>,
}

#[inline(always)]
fn read_row<const A: usize>(values: &[F128], row: usize) -> [F128; A] {
    let slice = &values[row * A..][..A];
    std::array::from_fn(|h| slice[h])
}

#[inline(always)]
fn bind_sparse_row<const A: usize>(
    values: &[F128],
    first: usize,
    count: usize,
    new_first: usize,
    idx: usize,
    challenge: F128,
) -> [F128; A] {
    let col_even = 2 * (new_first + idx);
    let end = first + count;
    let low = if col_even >= first {
        read_row::<A>(values, col_even - first)
    } else {
        [ONE; A]
    };
    let high = if col_even + 1 < end {
        read_row::<A>(values, col_even + 1 - first)
    } else {
        [ONE; A]
    };
    if low == high {
        return low;
    }
    fold_row(low, high, challenge)
}

fn sum_group<const A: usize>(
    first: usize,
    values: &[F128],
    column_weights: &[F128],
    outer: F128,
    prefix: &ColumnPrefix,
    endpoint: Endpoint,
) -> [F128; 4] {
    let count = values.len() / A;
    if count == 0 {
        return constant_evals(A, outer);
    }
    let end = first + count;
    let pair_start = first >> 1;
    let pair_end = end.div_ceil(2);
    let mut sums = RoundSums::default();
    let mut cursor = 0usize;
    let mut pair = pair_start;
    if first & 1 == 1 {
        let high = read_row::<A>(values, 0);
        sums.add_pair_of::<A>(column_weights[pair], [ONE; A], high, endpoint);
        cursor = 1;
        pair += 1;
    }
    let full_pairs = (count - cursor) / 2;
    let full_slice = &values[cursor * A..(cursor + 2 * full_pairs) * A];
    let (w_chunks, w_tail) = column_weights[pair..pair + full_pairs].as_chunks::<4>();
    for (chunk_idx, &[w0, w1, w2, w3]) in w_chunks.iter().enumerate() {
        let base = 8 * chunk_idx;
        sums.add_pair_of::<A>(
            w0,
            read_row(full_slice, base),
            read_row(full_slice, base + 1),
            endpoint,
        );
        sums.add_pair_of::<A>(
            w1,
            read_row(full_slice, base + 2),
            read_row(full_slice, base + 3),
            endpoint,
        );
        sums.add_pair_of::<A>(
            w2,
            read_row(full_slice, base + 4),
            read_row(full_slice, base + 5),
            endpoint,
        );
        sums.add_pair_of::<A>(
            w3,
            read_row(full_slice, base + 6),
            read_row(full_slice, base + 7),
            endpoint,
        );
    }
    let tail_row = 8 * w_chunks.len();
    for (offset, &weight) in w_tail.iter().enumerate() {
        let base = tail_row + 2 * offset;
        sums.add_pair_of::<A>(
            weight,
            read_row(full_slice, base),
            read_row(full_slice, base + 1),
            endpoint,
        );
    }
    cursor += 2 * full_pairs;
    pair += full_pairs;
    if cursor < count {
        let low = read_row::<A>(values, cursor);
        sums.add_pair_of::<A>(column_weights[pair], low, [ONE; A], endpoint);
    }
    group_evals::<A>(sums, outer, prefix, pair_start..pair_end)
}

impl SparseColumns {
    /// Gathers each group's explicit rows and, with an endpoint, the first
    /// round's sums in the same pass, handling arbitrary (even or odd) ranges.
    pub(super) fn from_rows(
        arity: usize,
        weights: (ColumnWeights, Vec<F128>),
        column_log: usize,
        ranges: impl Iterator<Item = (Range<usize>, bool)>,
        rows: &PatternRows<'_, '_>,
        endpoint: Option<Endpoint>,
    ) -> (Self, [F128; 4]) {
        if arity == 2 {
            Self::from_rows_of::<2>(
                weights,
                column_log,
                ranges,
                |i| rows.pair_of(i),
                |i| rows.row_of(i),
                endpoint,
            )
        } else {
            Self::from_rows_of::<4>(
                weights,
                column_log,
                ranges,
                |i| rows.pair_of(i),
                |i| rows.row_of(i),
                endpoint,
            )
        }
    }

    pub(super) fn from_rows_of<const A: usize>(
        weights: (ColumnWeights, Vec<F128>),
        column_log: usize,
        ranges: impl Iterator<Item = (Range<usize>, bool)>,
        pair_of: impl Fn(usize) -> [[F128; A]; 2] + Sync,
        row_of: impl Fn(usize) -> [F128; A] + Sync,
        endpoint: Option<Endpoint>,
    ) -> (Self, [F128; 4]) {
        let _span = tracing::info_span!("bitz.product_tree_dense", sparse = true).entered();
        let (column_weights, group_weights) = weights;
        let prefixes = endpoint.map(|_| column_weights.prefixes());
        let ranges = ranges.collect::<Vec<_>>();
        let (groups, evals): (Vec<_>, Vec<_>) = ranges
            .into_par_iter()
            .zip(&group_weights)
            .enumerate()
            .map(|(group, ((range, repeated), &outer))| {
                let column_weights = column_weights.get(repeated);
                let prefix = prefixes.as_ref().map(|p| &p[usize::from(repeated)]);
                let count = range.len();
                if count == 0 {
                    let evals = prefix.map_or([ZERO; 4], |_| constant_evals(A, outer));
                    return (
                        ColumnGroup {
                            repeated,
                            first: 0,
                            values: Vec::new(),
                        },
                        evals,
                    );
                }
                let first = range.start;
                let end = range.end;
                let offset = (group << column_log) + first;
                let mut values = F128::zeroed_vec(count * A);
                let pair_start = first >> 1;
                let pair_end = end.div_ceil(2);
                let mut sums = RoundSums::default();
                let mut cursor = 0usize;
                let mut pair = pair_start;
                if first & 1 == 1 {
                    let high = row_of(offset);
                    values[..A].copy_from_slice(&high);
                    if let Some(ep) = endpoint {
                        sums.add_pair_of::<A>(column_weights[pair], [ONE; A], high, ep);
                    }
                    cursor = 1;
                    pair += 1;
                }
                let full_pairs = (count - cursor) / 2;
                for k in 0..full_pairs {
                    let row_idx = cursor + 2 * k;
                    let [low, high] = pair_of(offset + row_idx);
                    let out = row_idx * A;
                    values[out..out + A].copy_from_slice(&low);
                    values[out + A..out + 2 * A].copy_from_slice(&high);
                    if let Some(ep) = endpoint {
                        sums.add_pair_of::<A>(column_weights[pair + k], low, high, ep);
                    }
                }
                cursor += 2 * full_pairs;
                pair += full_pairs;
                if cursor < count {
                    let low = row_of(offset + cursor);
                    values[cursor * A..(cursor + 1) * A].copy_from_slice(&low);
                    if let Some(ep) = endpoint {
                        sums.add_pair_of::<A>(column_weights[pair], low, [ONE; A], ep);
                    }
                }
                let evals = prefix.map_or([ZERO; 4], |prefix| {
                    group_evals::<A>(sums, outer, prefix, pair_start..pair_end)
                });
                (
                    ColumnGroup {
                        repeated,
                        first,
                        values,
                    },
                    evals,
                )
            })
            .unzip();
        let sparse = Self {
            arity: A,
            column_log,
            groups,
            column_weights,
            group_weights,
        };
        (sparse, evals.into_iter().fold([ZERO; 4], add_evals))
    }

    pub(super) fn round(&self, endpoint: Endpoint) -> [F128; 4] {
        if self.arity == 2 {
            self.round_of::<2>(endpoint)
        } else {
            self.round_of::<4>(endpoint)
        }
    }

    fn round_of<const A: usize>(&self, endpoint: Endpoint) -> [F128; 4] {
        let _span = tracing::info_span!("bitz.product_tree_dense", sparse = true).entered();
        let prefixes = self.column_weights.prefixes();
        self.groups
            .par_iter()
            .zip(&self.group_weights)
            .map(|(group, &outer)| {
                sum_group::<A>(
                    group.first,
                    &group.values,
                    self.column_weights.get(group.repeated),
                    outer,
                    &prefixes[usize::from(group.repeated)],
                    endpoint,
                )
            })
            .reduce(|| [ZERO; 4], add_evals)
    }

    /// Binds the low column variable. While column variables remain, each
    /// group binds in place (including odd boundary pairs) and sums the next
    /// round in the same pass; once `column_log` reaches 0, the one row per
    /// group moves into [`DenseLayer`].
    pub(super) fn bind(
        &mut self,
        challenge: F128,
        remaining_point: &[F128],
        endpoint: Option<Endpoint>,
    ) -> Result<(Option<DenseLayer>, [F128; 4]), ProductTreeError> {
        if self.arity == 2 {
            self.bind_of::<2>(challenge, remaining_point, endpoint)
        } else {
            self.bind_of::<4>(challenge, remaining_point, endpoint)
        }
    }

    fn bind_of<const A: usize>(
        &mut self,
        challenge: F128,
        remaining_point: &[F128],
        endpoint: Option<Endpoint>,
    ) -> Result<(Option<DenseLayer>, [F128; 4]), ProductTreeError> {
        let _span = tracing::info_span!("bitz.product_tree_dense", sparse = true).entered();
        self.column_log -= 1;
        if self.column_log > 0 {
            self.column_weights.bind();
            let prefixes = endpoint.map(|_| self.column_weights.prefixes());
            let evals = self
                .groups
                .par_iter_mut()
                .zip(&self.group_weights)
                .map(|(group, &outer)| {
                    // Restore both siblings before the high column bit becomes
                    // the active variable. Their difference is exactly zero.
                    if group.repeated && self.column_log == 1 {
                        debug_assert_eq!(group.first, 0);
                        group.values.resize(2 * A, ONE);
                        group.values.extend_from_within(..);
                        group.repeated = false;
                    }
                    let column_weights = self.column_weights.get(group.repeated);
                    let prefix = prefixes.as_ref().map(|p| &p[usize::from(group.repeated)]);
                    let old_first = group.first;
                    let old_count = group.values.len() / A;
                    if old_count == 0 {
                        group.first = 0;
                        return prefix.map_or([ZERO; 4], |_| constant_evals(A, outer));
                    }
                    let new_first = old_first >> 1;
                    let new_end = (old_first + old_count).div_ceil(2);
                    let new_count = new_end - new_first;
                    let next_pair_start = new_first >> 1;
                    let next_pair_end = new_end.div_ceil(2);
                    let mut sums = RoundSums::default();
                    let mut idx = 0usize;
                    let mut next_pair = next_pair_start;
                    if new_first & 1 == 1 {
                        let high = bind_sparse_row::<A>(
                            &group.values,
                            old_first,
                            old_count,
                            new_first,
                            0,
                            challenge,
                        );
                        group.values[..A].copy_from_slice(&high);
                        if let Some(ep) = endpoint {
                            sums.add_pair_of::<A>(column_weights[next_pair], [ONE; A], high, ep);
                        }
                        idx = 1;
                        next_pair += 1;
                    }
                    // Each next-round pair writes bound slots (p0, p1) after
                    // reading both inputs; the next iteration starts at old
                    // slot >= 2*(p0 + 2) - 1 > p1, so writes never clobber reads.
                    let full_pairs = (new_count - idx) / 2;
                    for k in 0..full_pairs {
                        let p0 = idx + 2 * k;
                        let p1 = p0 + 1;
                        let start = 2 * (new_first + p0);
                        let end = start + 4;
                        let [low, high] = if start >= old_first && end <= old_first + old_count {
                            let base = (start - old_first) * A;
                            let rows = group.values[base..base + 4 * A].as_chunks::<A>().0;
                            [
                                fold_row(rows[0], rows[1], challenge),
                                fold_row(rows[2], rows[3], challenge),
                            ]
                        } else {
                            [p0, p1].map(|p| {
                                bind_sparse_row::<A>(
                                    &group.values,
                                    old_first,
                                    old_count,
                                    new_first,
                                    p,
                                    challenge,
                                )
                            })
                        };
                        group.values[p0 * A..(p0 + 1) * A].copy_from_slice(&low);
                        group.values[p1 * A..(p1 + 1) * A].copy_from_slice(&high);
                        if let Some(ep) = endpoint {
                            sums.add_pair_of::<A>(column_weights[next_pair + k], low, high, ep);
                        }
                    }
                    idx += 2 * full_pairs;
                    next_pair += full_pairs;
                    if idx < new_count {
                        let low = bind_sparse_row::<A>(
                            &group.values,
                            old_first,
                            old_count,
                            new_first,
                            idx,
                            challenge,
                        );
                        group.values[idx * A..(idx + 1) * A].copy_from_slice(&low);
                        if let Some(ep) = endpoint {
                            sums.add_pair_of::<A>(column_weights[next_pair], low, [ONE; A], ep);
                        }
                    }
                    group.first = new_first;
                    group.values.truncate(new_count * A);
                    prefix.map_or([ZERO; 4], |prefix| {
                        group_evals::<A>(sums, outer, prefix, next_pair_start..next_pair_end)
                    })
                })
                .reduce(|| [ZERO; 4], add_evals);
            return Ok((None, evals));
        }

        let mut values = F128::zeroed_vec(self.groups.len() * A);
        values
            .par_chunks_exact_mut(A)
            .zip(&self.groups)
            .for_each(|(out, group)| {
                let old_count = group.values.len() / A;
                if old_count == 0 {
                    out.fill(ONE);
                } else {
                    let bound = bind_sparse_row::<A>(
                        &group.values,
                        group.first,
                        old_count,
                        0,
                        0,
                        challenge,
                    );
                    out.copy_from_slice(&bound);
                }
            });
        let dense = DenseLayer::new(values, A, remaining_point)?;
        let evals = endpoint.map_or(Ok([ZERO; 4]), |ep| dense.round(ep))?;
        Ok((Some(dense), evals))
    }
}

fn group_evals<const A: usize>(
    sums: RoundSums,
    outer: F128,
    prefix: &ColumnPrefix,
    pairs: Range<usize>,
) -> [F128; 4] {
    let padding = constant_evals(A, outer * prefix.outside(&pairs));
    add_evals(sums.scaled_of::<A>(outer), padding)
}
