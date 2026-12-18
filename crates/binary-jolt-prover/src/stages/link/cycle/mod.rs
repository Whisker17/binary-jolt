pub(crate) mod prepare;

use super::words::LinkDense;
use crate::stages::hosted::device::PortLinkColumn;
#[cfg(feature = "allocative")]
use allocative::Allocative;
use binary_jolt_kernels::link::RecordKernelError;
use binary_jolt_kernels::router::cycle::CycleSupport;
use jolt_field::{Accumulator, F128Accumulator, One, Zero, F128};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, SumcheckError};
use rayon::prelude::*;
use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use tracing::Level;

/// Native word columns are logically dense; record lanes and weights carry only
/// their nonzero support.
#[cfg_attr(feature = "allocative", derive(Allocative))]
pub(crate) enum LinkColumn {
    #[cfg_attr(
        not(any(test, feature = "test-utils")),
        expect(
            dead_code,
            reason = "only the port link test fixture and link core unit tests construct dense link columns"
        )
    )]
    Dense(Arc<LinkDense>),
    Sparse(Vec<(usize, F128)>),
    /// A port link's segmented support, traversed and bound per segment.
    Support(CycleSupport),
    /// The constant one, a port link's public code term.
    #[cfg_attr(
        not(any(test, feature = "test-utils")),
        expect(
            dead_code,
            reason = "only the port link test fixture builds a port link prover since the CUDA router core was removed"
        )
    )]
    One,
}

impl LinkColumn {
    pub(crate) fn device_view(&self) -> PortLinkColumn<'_> {
        match self {
            Self::Dense(table) => table.device_view(),
            Self::Sparse(entries) => PortLinkColumn::Sparse(entries),
            Self::Support(support) => PortLinkColumn::Support(support),
            Self::One => PortLinkColumn::One,
        }
    }
}

#[cfg_attr(feature = "allocative", derive(Allocative))]
pub(crate) struct LinkCore {
    pub(crate) rounds: usize,
    pub(crate) emitted: usize,
    pub(crate) bound: usize,
    pub(crate) columns: Vec<LinkColumn>,
    pub(crate) terms: Vec<LinkProduct>,
    pub(crate) claim: F128,
    pub(crate) family: &'static str,
    pub(crate) first: Option<[F128; 3]>,
}

#[cfg_attr(feature = "allocative", derive(Allocative))]
pub(crate) struct LinkProduct {
    pub(crate) coefficient: F128,
    pub(crate) sparse: usize,
    pub(crate) other: Vec<usize>,
}

/// A sparse column's occupied pairs `(pair, low, high)`.
enum LinkPairs<'a> {
    Flat(Vec<(usize, F128, F128)>),
    /// Each segment's pairs in its own task.
    Support(&'a CycleSupport),
}

impl LinkPairs<'_> {
    /// Folds `add` over the pairs in parallel and merges the partial sums.
    fn sum<const N: usize>(
        &self,
        add: impl Fn(&mut [F128Accumulator; N], (usize, F128, F128)) + Sync + Send,
    ) -> [F128Accumulator; N] {
        let zero = || [F128Accumulator::default(); N];
        let merge = |mut left: [F128Accumulator; N], right: [F128Accumulator; N]| {
            for (left, right) in left.iter_mut().zip(right) {
                left.merge(right);
            }
            left
        };
        match self {
            Self::Flat(pairs) => (pairs.par_chunks(256))
                .map(|chunk| {
                    let mut sums = zero();
                    for &pair in chunk {
                        add(&mut sums, pair);
                    }
                    sums
                })
                .reduce(zero, merge),
            Self::Support(support) => (support.pairs())
                .fold(zero, |mut sums, (row, [low, high])| {
                    add(&mut sums, (row, low, high));
                    sums
                })
                .reduce(zero, merge),
        }
    }
}

impl LinkColumn {
    pub(crate) fn at(&self, row: usize) -> F128 {
        match self {
            Self::Dense(table) => table.at(row),
            Self::Sparse(values) => values
                .binary_search_by_key(&row, |&(index, _)| index)
                .map_or(F128::zero(), |index| values[index].1),
            Self::Support(support) => support.at(row),
            Self::One => F128::one(),
        }
    }

    fn bind(&mut self, challenge: F128) {
        match self {
            Self::Dense(table) => *table = table.bind(challenge),
            Self::Sparse(values) => {
                let mut read = 0;
                let mut write = 0;
                while read < values.len() {
                    let row = values[read].0 / 2;
                    let mut pair = [F128::zero(); 2];
                    while read < values.len() && values[read].0 / 2 == row {
                        pair[values[read].0 % 2] = values[read].1;
                        read += 1;
                    }
                    let delta = pair[0] + pair[1];
                    let value = pair[0]
                        + if delta == F128::zero() {
                            F128::zero()
                        } else if delta == F128::one() {
                            challenge
                        } else {
                            challenge * delta
                        };
                    if value != F128::zero() {
                        values[write] = (row, value);
                        write += 1;
                    }
                }
                values.truncate(write);
            }
            Self::Support(support) => support.bind(challenge),
            Self::One => {}
        }
    }

    fn pairs(&self) -> Option<LinkPairs<'_>> {
        let values = match self {
            Self::Sparse(values) => values,
            Self::Support(support) => return Some(LinkPairs::Support(support)),
            Self::Dense(_) | Self::One => return None,
        };
        let mut pairs = Vec::with_capacity(values.len());
        for &(index, value) in values {
            let row = index / 2;
            if let Some((previous, _, high)) = pairs.last_mut() {
                if *previous == row {
                    *high = value;
                    continue;
                }
            }
            let zero = F128::zero();
            pairs.push(if index % 2 == 0 {
                (row, value, zero)
            } else {
                (row, zero, value)
            });
        }
        Some(LinkPairs::Flat(pairs))
    }
}

// Each sparse column is sorted by row; repeated streams retain their multiplicity.
fn merge_sparse_streams(streams: &[&[(usize, F128)]]) -> Vec<(usize, F128)> {
    fn merge(left: &[(usize, F128)], right: &[(usize, F128)]) -> Vec<(usize, F128)> {
        let mut result = Vec::with_capacity(left.len() + right.len());
        let (mut i, mut j) = (0, 0);
        while i < left.len() && j < right.len() {
            match left[i].0.cmp(&right[j].0) {
                Ordering::Less => {
                    result.push(left[i]);
                    i += 1;
                }
                Ordering::Greater => {
                    result.push(right[j]);
                    j += 1;
                }
                Ordering::Equal => {
                    result.push((left[i].0, left[i].1 + right[j].1));
                    i += 1;
                    j += 1;
                }
            }
        }
        result.extend_from_slice(&left[i..]);
        result.extend_from_slice(&right[j..]);
        result
    }

    fn balanced(streams: &[&[(usize, F128)]]) -> Vec<(usize, F128)> {
        match streams {
            [] => Vec::new(),
            [stream] => stream.to_vec(),
            [left, right] => merge(left, right),
            _ => {
                let (left, right) = streams.split_at(streams.len() / 2);
                merge(&balanced(left), &balanced(right))
            }
        }
    }

    // Retain zero partial sums until every occurrence of a row has contributed.
    let mut result = balanced(streams);
    let (mut read, mut write) = (0, 0);
    while read < result.len() {
        let (row, mut value) = result[read];
        read += 1;
        while read < result.len() && result[read].0 == row {
            value += result[read].1;
            read += 1;
        }
        if value != F128::zero() {
            result[write] = (row, value);
            write += 1;
        }
    }
    result.truncate(write);
    result
}

impl LinkCore {
    pub(crate) fn fuse(&mut self) {
        let _span = tracing::info_span!("mext.link.setup.fuse").entered();
        // F128 has no numerical ordering; raw polynomial coefficients are keys only.
        let mut by_other: BTreeMap<(u128, Vec<usize>), Vec<usize>> = BTreeMap::new();
        for term in self.terms.drain(..) {
            by_other
                .entry((term.coefficient.to_raw(), term.other))
                .or_default()
                .push(term.sparse);
        }
        let mut combined = BTreeMap::new();
        let mut terms = Vec::new();
        for ((coefficient, other), mut sparse) in by_other {
            sparse.sort_unstable();
            let column = if sparse.len() == 1 {
                sparse[0]
            } else if let Some(&column) = combined.get(&sparse) {
                column
            } else {
                let supports: Option<Vec<_>> = (sparse.iter())
                    .map(|&column| match &self.columns[column] {
                        LinkColumn::Support(support) => Some(support),
                        _ => None,
                    })
                    .collect();
                let values = if let Some(supports) = supports {
                    LinkColumn::Support(CycleSupport::merge(&supports))
                } else {
                    let entries: Vec<Cow<'_, [(usize, F128)]>> = (sparse.iter())
                        .filter_map(|&column| match &self.columns[column] {
                            LinkColumn::Sparse(entries) => Some(Cow::Borrowed(entries.as_slice())),
                            LinkColumn::Support(support) => Some(Cow::Owned(support.flatten())),
                            LinkColumn::Dense(_) | LinkColumn::One => None,
                        })
                        .collect();
                    let streams: Vec<_> = entries.iter().map(|entries| &**entries).collect();
                    LinkColumn::Sparse(merge_sparse_streams(&streams))
                };
                let column = self.columns.len();
                self.columns.push(values);
                let _ = combined.insert(sparse, column);
                column
            };
            terms.push(LinkProduct {
                coefficient: F128::from_raw(coefficient),
                sparse: column,
                other,
            });
        }
        let mut by_weight: BTreeMap<(usize, u128), Vec<usize>> = BTreeMap::new();
        for term in terms {
            by_weight
                .entry((term.sparse, term.coefficient.to_raw()))
                .or_default()
                .extend(term.other);
        }
        self.terms = by_weight
            .into_iter()
            .map(|((sparse, coefficient), other)| LinkProduct {
                sparse,
                coefficient: F128::from_raw(coefficient),
                other,
            })
            .collect();
    }

    pub(crate) fn coefficients(&self, initial: bool) -> [F128; 3] {
        let mut pairs: Vec<_> = (0..self.columns.len()).map(|_| None).collect();
        for term in &self.terms {
            if pairs[term.sparse].is_none() {
                pairs[term.sparse] = self.columns[term.sparse].pairs();
            }
        }
        let mut grouped = BTreeMap::<usize, Vec<usize>>::new();
        if initial {
            for (index, term) in self.terms.iter().enumerate() {
                if term
                    .other
                    .iter()
                    .all(|&i| matches!(self.columns[i], LinkColumn::Dense(_)))
                {
                    grouped.entry(term.sparse).or_default().push(index);
                }
            }
        }
        let mut skipped = BTreeSet::new();
        let mut aggregates = Vec::new();
        for (sparse, terms) in grouped {
            if terms.len() < 2 {
                continue;
            }
            let sources: Vec<_> = terms
                .iter()
                .flat_map(|&index| {
                    let term = &self.terms[index];
                    term.other.iter().filter_map(|&i| match &self.columns[i] {
                        LinkColumn::Dense(table) => Some((term.coefficient, Arc::clone(table))),
                        LinkColumn::Sparse(_) | LinkColumn::Support(_) | LinkColumn::One => None,
                    })
                })
                .collect();
            if let Some(table) = LinkDense::combine(&sources) {
                skipped.extend(terms);
                aggregates.push((sparse, table));
            }
        }
        let high: F128 = aggregates
            .par_iter()
            .map(|(sparse, table)| {
                let Some(pairs) = &pairs[*sparse] else {
                    return F128::zero();
                };
                let [sum] = pairs.sum(|[sum], (row, _, high)| {
                    Self::accumulate(sum, high, table.at(2 * row + 1));
                });
                sum.reduce()
            })
            .sum();
        let mut coefficients = self
            .terms
            .par_iter()
            .enumerate()
            .map(|(index, term)| {
                let Some(pairs) = &pairs[term.sparse] else {
                    return [F128::zero(); 3];
                };
                let raw = pairs.sum(|sum: &mut [F128Accumulator; 3], (row, low, high)| {
                    let other_low: F128 = term
                        .other
                        .iter()
                        .map(|&column| self.columns[column].at(2 * row))
                        .sum();
                    let other_high: F128 = if self.rounds == self.bound {
                        other_low
                    } else {
                        term.other
                            .iter()
                            .map(|&column| self.columns[column].at(2 * row + 1))
                            .sum()
                    };
                    Self::accumulate(&mut sum[0], low, other_low);
                    Self::accumulate(&mut sum[2], low + high, other_low + other_high);
                    if initial && !skipped.contains(&index) {
                        Self::accumulate(&mut sum[1], high, other_high);
                    }
                });
                raw.map(|raw| term.coefficient * raw.reduce())
            })
            .reduce(
                || [F128::zero(); 3],
                |a, b| std::array::from_fn(|i| a[i] + b[i]),
            );
        coefficients[1] += high;
        [
            coefficients[0],
            coefficients[0] + coefficients[1] + coefficients[2],
            coefficients[2],
        ]
    }

    fn accumulate(sum: &mut F128Accumulator, a: F128, b: F128) {
        if a == F128::zero() || b == F128::zero() {
            return;
        }
        if a == F128::one() {
            sum.add(b);
        } else if b == F128::one() {
            sum.add(a);
        } else {
            sum.fmadd(a, b);
        }
    }

    fn bind(&mut self, challenge: F128) -> Result<(), SumcheckError<F128>> {
        let _keccak = (self.family == "keccak")
            .then(|| tracing::info_span!("keccak.cpu.cycle_link_round").entered());
        let bind = tracing::info_span!("mext.link.bind", family = self.family);
        let _span = bind.enter();
        let trace_columns = tracing::enabled!(Level::INFO);
        // Finish the shared source folds before the aggregate consumes them.
        let first_aggregate = self
            .columns
            .iter()
            .position(
                |column| matches!(column, LinkColumn::Dense(table) if table.needs_source_folds()),
            )
            .unwrap_or(self.columns.len());
        let (sources, aggregates) = self.columns.split_at_mut(first_aggregate);
        for columns in [sources, aggregates] {
            columns.par_iter_mut().for_each_init(
                || {
                    if !trace_columns {
                        return None;
                    }
                    // A Rayon worker does not inherit a scoped dispatcher, and the registry
                    // resolves the parent id in the worker's default dispatcher when the span
                    // opens and again when it closes.
                    bind.with_subscriber(|(id, dispatch)| {
                        let default = tracing::dispatcher::set_default(dispatch);
                        let column =
                            tracing::info_span!(parent: id, "mext.link.bind.column").entered();
                        (column, default)
                    })
                },
                |_, column| column.bind(challenge),
            );
        }
        self.bound += 1;
        Ok(())
    }

    pub(crate) fn sequence_error(&self, requested: usize) -> SumcheckError<F128> {
        SumcheckError::backend(RecordKernelError::Sequence {
            emitted: self.emitted,
            bound: self.bound,
            requested,
        })
    }
}

impl ProveRounds<F128> for LinkCore {
    fn num_rounds(&self) -> usize {
        self.rounds
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let _keccak = (self.family == "keccak")
            .then(|| tracing::info_span!("keccak.cpu.cycle_link_round").entered());
        let _span = tracing::info_span!("mext.link.round", family = self.family, round).entered();
        if round == 0 && bind.is_none() && self.bound == 0 && self.emitted == 1 {
            if let Some(first) = self.first {
                if previous_claim != self.claim {
                    return Err(SumcheckError::RoundCheckFailed {
                        round,
                        expected: previous_claim,
                        actual: self.claim,
                    });
                }
                return Ok(UnivariatePoly::new(first.to_vec()));
            }
        }
        if round != self.emitted
            || round >= self.rounds
            || bind.is_some() != (round > 0)
            || self.bound != round.saturating_sub(1)
        {
            return Err(self.sequence_error(round));
        }
        if let Some(challenge) = bind {
            self.bind(challenge)?;
        }
        let coefficients = if round == 0 {
            self.first.unwrap_or_else(|| self.coefficients(true))
        } else {
            {
                let mut coefficients = self.coefficients(false);
                coefficients[1] = previous_claim + coefficients[2];
                coefficients
            }
        };
        let expected = if round == 0 {
            self.claim
        } else {
            previous_claim
        };
        let actual = coefficients[1] + coefficients[2];
        if actual != expected {
            return Err(SumcheckError::RoundCheckFailed {
                round,
                expected,
                actual,
            });
        }
        self.emitted += 1;
        // The declared quadratic degree retains a zero leading coefficient in the wire message.
        Ok(UnivariatePoly::new(coefficients.to_vec()))
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        let _keccak = (self.family == "keccak")
            .then(|| tracing::info_span!("keccak.cpu.cycle_link_finish").entered());
        let _span = tracing::info_span!("mext.link.finish", family = self.family).entered();
        if self.emitted != self.rounds || self.bound + 1 != self.rounds {
            return Err(self.sequence_error(self.rounds));
        }
        self.bind(bind)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::merge_sparse_streams;
    use jolt_field::F128;

    #[test]
    fn sparse_stream_merge_matches_fixed_rows() {
        let f = F128::from_raw;
        let high = 1u128 << 127;
        let first = [(1, f(3)), (1, f(5)), (4, f(9)), (7, f(high | 3)), (8, f(0))];
        let second = [
            (0, f(8)),
            (1, f(2)),
            (4, f(9)),
            (5, f(12)),
            (7, f(high | 1)),
        ];
        let third = [(1, f(4)), (4, f(7)), (5, f(3)), (6, f(10))];
        let empty: &[(usize, F128)] = &[];

        assert_eq!(merge_sparse_streams(&[]), [] as [(usize, F128); 0]);
        assert_eq!(
            merge_sparse_streams(&[empty, empty]),
            [] as [(usize, F128); 0]
        );
        assert_eq!(
            merge_sparse_streams(&[&first]),
            vec![(1, f(6)), (4, f(9)), (7, f(high | 3))]
        );
        assert_eq!(
            merge_sparse_streams(&[&first, &second]),
            vec![(0, f(8)), (1, f(4)), (5, f(12)), (7, f(2))]
        );
        assert_eq!(
            merge_sparse_streams(&[&first, &second, &third, empty]),
            vec![(0, f(8)), (4, f(7)), (5, f(15)), (6, f(10)), (7, f(2))]
        );
        for stream in [first.as_slice(), second.as_slice(), third.as_slice(), empty] {
            assert_eq!(
                merge_sparse_streams(&[stream, stream]),
                [] as [(usize, F128); 0]
            );
        }
    }
}
