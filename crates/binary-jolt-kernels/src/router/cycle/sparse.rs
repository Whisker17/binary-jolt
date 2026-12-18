use super::support::{Cursor, CycleSupport};
use crate::fold::DenseFoldError;
use crate::round::fold_adjacent;
#[cfg(feature = "trace-timing")]
use jolt_field::Zero;
use jolt_field::F128;
use rayon::prelude::*;
use std::alloc::Layout;
use std::mem::size_of;
use std::ops::Range;
use thiserror::Error;

/// Compares dense field storage with a backend's sparse payload after coalescing.
/// The strict inequality retains sparse storage when payload sizes are equal.
fn dense_is_smaller(dense_bytes: usize, sparse_bytes: usize) -> bool {
    dense_bytes < sparse_bytes
}

/// Largest live count whose sparse payload is no larger than the dense payload.
/// A zero entry size retains sparse storage at every representable count.
pub fn dense_above(domain: usize, sparse_entry_bytes: usize) -> Option<usize> {
    let dense_bytes = domain.checked_mul(size_of::<F128>())?;
    if sparse_entry_bytes == 0 {
        return Some(usize::MAX);
    }
    let first_at_least = dense_bytes.div_ceil(sparse_entry_bytes);
    let crosses = first_at_least
        .checked_mul(sparse_entry_bytes)
        .is_none_or(|sparse_bytes| dense_is_smaller(dense_bytes, sparse_bytes));
    Some(first_at_least - usize::from(crosses))
}

/// Invalid domain or access to a projected cycle column.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum SparseCycleError {
    #[error(transparent)]
    Fold(#[from] DenseFoldError),
    #[error("cycle exponent {log_t} cannot represent a field table")]
    Dimension { log_t: usize },
    #[error("cycle index {index} is outside domain {domain}")]
    Index { index: usize, domain: usize },
    #[error("a scalar cycle column cannot be bound again")]
    ScalarBind,
    #[error("cycle column with domain {domain} has not reached its endpoint")]
    Unfinished { domain: usize },
    #[error("cycle columns over domains {left} and {right} cannot be summed")]
    Domain { left: usize, right: usize },
}

#[derive(Debug)]
enum Storage {
    Sparse(CycleSupport),
    Dense(Vec<F128>),
}

/// A low-first cycle column with sorted support, coalesced after every bind.
/// Construction retains sparse storage even when its initial support is dense.
#[derive(Debug)]
pub struct SparseCycleColumn {
    domain: usize,
    storage: Storage,
}

pub enum CycleColumnStorage<'a> {
    Sparse(&'a CycleSupport),
    Dense(&'a [F128]),
}

impl SparseCycleColumn {
    pub fn storage(&self) -> CycleColumnStorage<'_> {
        match &self.storage {
            Storage::Sparse(support) => CycleColumnStorage::Sparse(support),
            Storage::Dense(values) => CycleColumnStorage::Dense(values),
        }
    }

    /// Accepts unordered entries with repeated cycles. Input that is already
    /// strictly increasing skips the sort. Cycle indices are stored as `u32`,
    /// so the domain is at most `2^32` rows.
    pub fn new(log_t: usize, entries: Vec<(usize, F128)>) -> Result<Self, SparseCycleError> {
        let domain = Self::domain(log_t)?;
        if let Some(&(index, _)) = entries
            .par_iter()
            .find_first(|&&(index, _)| index >= domain)
        {
            return Err(SparseCycleError::Index { index, domain });
        }
        Self::from_support(log_t, CycleSupport::from_entries(entries)?)
    }

    pub fn from_support(log_t: usize, support: CycleSupport) -> Result<Self, SparseCycleError> {
        let domain = Self::domain(log_t)?;
        if let Some(index) = support.last().filter(|&index| index >= domain) {
            return Err(SparseCycleError::Index { index, domain });
        }
        Ok(Self {
            domain,
            storage: Storage::Sparse(support),
        })
    }

    fn domain(log_t: usize) -> Result<usize, SparseCycleError> {
        1usize
            .checked_shl(u32::try_from(log_t).unwrap_or(u32::MAX))
            .filter(|&len| u32::try_from(len - 1).is_ok() && Layout::array::<F128>(len).is_ok())
            .ok_or(SparseCycleError::Dimension { log_t })
    }

    /// Adds `other` pointwise; the sum keeps sparse storage.
    pub fn add(&mut self, other: Self) -> Result<(), SparseCycleError> {
        if self.domain != other.domain {
            return Err(SparseCycleError::Domain {
                left: self.domain,
                right: other.domain,
            });
        }
        let empty = Storage::Sparse(CycleSupport::default());
        let left = Self::into_support(std::mem::replace(&mut self.storage, empty))?;
        let right = Self::into_support(other.storage)?;
        self.storage = Storage::Sparse(CycleSupport::merge(&[&left, &right]));
        Ok(())
    }

    fn into_support(storage: Storage) -> Result<CycleSupport, SparseCycleError> {
        match storage {
            Storage::Sparse(support) => Ok(support),
            Storage::Dense(values) => Ok(CycleSupport::from_dense(&values)),
        }
    }

    pub fn domain_len(&self) -> usize {
        self.domain
    }

    pub fn retained_bytes(&self) -> usize {
        match &self.storage {
            Storage::Sparse(support) => support.bytes(),
            Storage::Dense(values) => values.capacity() * size_of::<F128>(),
        }
    }

    pub(super) fn is_dense(&self) -> bool {
        matches!(self.storage, Storage::Dense(_))
    }

    pub(super) fn entry_count(&self) -> usize {
        match &self.storage {
            Storage::Sparse(support) => support.len(),
            Storage::Dense(values) => values.len(),
        }
    }

    #[cfg(feature = "trace-timing")]
    pub(super) fn tile_activity(&self, tile_pairs: usize) -> (usize, usize, usize) {
        let pairs = self.domain / 2;
        (0..pairs.div_ceil(tile_pairs))
            .into_par_iter()
            .map(|tile| {
                let start = tile * tile_pairs;
                let (mut visited, mut active) = (0, 0);
                for (_, weights) in self.pairs_in(start..pairs.min(start + tile_pairs)) {
                    visited += 1;
                    active += usize::from(!weights.iter().all(Zero::is_zero));
                }
                (visited, active, usize::from(active > 0))
            })
            .reduce(|| (0, 0, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2))
    }

    #[cfg(test)]
    fn pair(&self, pair: usize) -> Result<[F128; 2], SparseCycleError> {
        if pair >= self.domain / 2 {
            return Err(SparseCycleError::Index {
                index: pair,
                domain: self.domain / 2,
            });
        }
        Ok([self.at(2 * pair), self.at(2 * pair + 1)])
    }

    pub fn value(&self) -> Result<F128, SparseCycleError> {
        if self.domain != 1 {
            return Err(SparseCycleError::Unfinished {
                domain: self.domain,
            });
        }
        Ok(self.at(0))
    }

    pub fn bind(&mut self, challenge: F128) -> Result<(), SparseCycleError> {
        if self.domain == 1 {
            return Err(SparseCycleError::ScalarBind);
        }
        self.domain /= 2;
        match &mut self.storage {
            Storage::Sparse(support) => {
                // Past half density the next bind does fewer multiplications
                // dense (one per pair) than sparse (one per entry).
                support.bind(challenge);
                if let Some(table) = support.densify(self.domain, self.domain / 2) {
                    self.storage = Storage::Dense(table);
                }
            }
            Storage::Dense(values) => {
                fold_adjacent(values, challenge)?;
            }
        }
        Ok(())
    }

    fn at(&self, index: usize) -> F128 {
        match &self.storage {
            Storage::Sparse(support) => support.at(index),
            Storage::Dense(values) => values[index],
        }
    }

    /// The pairs in `pairs`, found by binary search on a sparse support.
    pub(crate) fn pairs_in(&self, pairs: Range<usize>) -> SparsePairs<'_> {
        match &self.storage {
            Storage::Sparse(support) => {
                SparsePairs::Sparse(support.cursor(2 * pairs.start..2 * pairs.end))
            }
            Storage::Dense(values) => SparsePairs::Dense { values, pairs },
        }
    }
}

pub(crate) enum SparsePairs<'a> {
    Sparse(Cursor<'a>),
    Dense {
        values: &'a [F128],
        pairs: Range<usize>,
    },
}

impl SparsePairs<'_> {
    /// Looks up a pair within the tile. Sparse lookups use ascending pair indices.
    pub(super) fn take_ordered_pair(&mut self, pair: usize) -> [F128; 2] {
        match self {
            Self::Sparse(cursor) => cursor.pair(pair),
            Self::Dense { values, .. } => [values[2 * pair], values[2 * pair + 1]],
        }
    }
}

impl Iterator for SparsePairs<'_> {
    type Item = (usize, [F128; 2]);

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Sparse(cursor) => cursor.next_pair(),
            Self::Dense { values, pairs } => pairs
                .next()
                .map(|pair| (pair, [values[2 * pair], values[2 * pair + 1]])),
        }
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "small fixed fixtures have valid domains and bind counts"
    )]

    use super::super::support::RUN;
    use super::{dense_above, dense_is_smaller, SparseCycleColumn, Storage};
    use crate::round::bind_pair;
    use jolt_field::{Zero, F128};

    #[test]
    fn sparse_crossover_uses_the_backend_payload_and_strict_inequality() {
        assert!(!dense_is_smaller(80, 80));
        assert!(dense_is_smaller(64, 80));
        assert!(!dense_is_smaller(64, 60));
        assert!(dense_is_smaller(64, 96));
        assert!(!dense_is_smaller(16, 0));
        assert_eq!(dense_above(5, 20), Some(4));
        assert_eq!(dense_above(4, 20), Some(3));
        assert_eq!(dense_above(4, 0), Some(usize::MAX));
        let largest_domain = usize::MAX / 16;
        assert_eq!(
            dense_above(largest_domain, 20),
            Some(16 * largest_domain / 20)
        );
        assert_eq!(dense_above(largest_domain + 1, 20), None);
    }

    #[test]
    fn sparse_cycle_binding_coalesces_and_preserves_mle() {
        let a = F128::from_raw(11);
        let b = F128::from_raw(19);
        let r = F128::from_raw(7);
        let s = F128::from_raw(13);
        let mut column = SparseCycleColumn::new(2, vec![(0, a), (3, b), (1, b), (1, b)]).unwrap();
        column.bind(r).unwrap();
        assert_eq!(
            column.pair(0).unwrap(),
            [a * (F128::from_raw(1) + r), b * r]
        );
        column.bind(s).unwrap();
        assert_eq!(
            column.value().unwrap(),
            a * (F128::from_raw(1) + r) * (F128::from_raw(1) + s) + b * r * s
        );
    }

    // keep: (b) a bind densifies past half density, as at the lane base
    #[test]
    fn sparse_cycle_densifies_after_binding_past_half_density() {
        let mut column = SparseCycleColumn::new(
            2,
            (0..4).map(|i| (i, F128::from_raw(i as u128 + 1))).collect(),
        )
        .unwrap();
        assert!(matches!(column.storage, Storage::Sparse(_)));
        column.bind(F128::from_raw(9)).unwrap();
        assert!(matches!(column.storage, Storage::Dense(_)));
        let occupied = |pairs: usize| {
            let mut column = SparseCycleColumn::new(
                3,
                (0..pairs)
                    .map(|pair| (2 * pair, F128::from_raw(pair as u128 + 1)))
                    .collect(),
            )
            .unwrap();
            column.bind(F128::from_raw(9)).unwrap();
            matches!(column.storage, Storage::Dense(_))
        };
        assert!(occupied(3));
        assert!(!occupied(2));
        let mut zero = SparseCycleColumn::new(5, Vec::new()).unwrap();
        zero.bind(F128::from_raw(3)).unwrap();
        assert!(zero.pairs_in(0..16).next().is_none());
        assert_eq!(zero.at(0), F128::zero());
    }

    // keep: (c) a bind split into parallel runs matches the dense fold of the same column
    #[test]
    fn sparse_cycle_bind_across_runs_matches_dense_fold() {
        let log_t = 19;
        let entries: Vec<_> = (0..1usize << log_t)
            .filter(|cycle| matches!(cycle % 8, 0 | 1 | 3))
            .map(|cycle| (cycle, F128::from_raw((cycle as u128 * 0x9e37) % 1021 + 1)))
            .collect();
        assert!(entries.len() > 4 * RUN);
        let mut dense = vec![F128::zero(); 1 << log_t];
        for &(cycle, value) in &entries {
            dense[cycle] = value;
        }
        let mut column = SparseCycleColumn::new(log_t, entries).unwrap();
        for challenge in [3, 29, 1, 0].map(F128::from_raw) {
            column.bind(challenge).unwrap();
            dense = (dense.as_chunks::<2>().0.iter())
                .map(|&[even, odd]| bind_pair(even, odd, challenge))
                .collect();
            for (index, &value) in dense.iter().enumerate() {
                assert_eq!(column.at(index), value, "cycle {index}");
            }
        }
    }
}
