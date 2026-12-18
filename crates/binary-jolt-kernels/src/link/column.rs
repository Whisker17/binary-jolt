use super::{fused, RecordKernelError, SERIAL_ROWS, ZERO};
use jolt_field::F128;
use rayon::prelude::*;
use std::collections::HashSet;
use std::sync::{Arc, OnceLock};

/// An immutable primitive column whose folds can be shared by independently
/// driven kernels. A different challenge forks the column without changing
/// the cached successor.
#[derive(Clone)]
pub struct RecordColumn(pub(super) Arc<ColumnStorage>);

pub(super) struct ColumnStorage {
    pub(super) values: Vec<F128>,
    pub(super) logical_len: usize,
    pub(super) support_bound: usize,
    pub(super) tail: F128,
    pub(super) next: OnceLock<(F128, RecordColumn)>,
}

/// A compact column at its current fold level.
pub struct RecordColumnView<'a> {
    /// Equal for consumers of the same level. Valid while that level is retained.
    pub identity: usize,
    pub prefix: &'a [F128],
    pub logical_len: usize,
    pub tail: F128,
}

impl From<Vec<F128>> for RecordColumn {
    fn from(values: Vec<F128>) -> Self {
        let logical_len = values.len();
        let tail = values.last().copied().unwrap_or(ZERO);
        Self::compact(values, logical_len, tail)
    }
}

impl RecordColumn {
    /// Borrows the values and identity used by a device fold.
    pub fn device_view(&self) -> RecordColumnView<'_> {
        RecordColumnView {
            identity: Arc::as_ptr(&self.0).addr(),
            prefix: &self.0.values,
            logical_len: self.0.logical_len,
            tail: self.0.tail,
        }
    }

    /// Represents `logical_len` evaluations with `tail` at every index past
    /// `values`. Rejects a prefix longer than the logical domain; the kernel
    /// separately checks the domain size and variable scopes.
    pub fn from_prefix(
        values: Vec<F128>,
        logical_len: usize,
        tail: F128,
    ) -> Result<Self, RecordKernelError> {
        if values.len() > logical_len {
            return Err(RecordKernelError::Prefix {
                actual: values.len(),
                logical_len,
            });
        }
        Ok(Self::compact(values, logical_len, tail))
    }

    fn compact(values: Vec<F128>, logical_len: usize, tail: F128) -> Self {
        let tail = Self::stored_tail(&values, logical_len, tail);
        let last_nonzero = values.iter().rposition(|&value| value != ZERO);
        let last_varying = values.iter().rposition(|&value| value != tail);
        Self::scanned(values, logical_len, tail, last_nonzero, last_varying)
    }

    /// The tail of a prefix: its last value when it fills the domain.
    pub(super) fn stored_tail(values: &[F128], logical_len: usize, tail: F128) -> F128 {
        if values.len() == logical_len {
            values.last().copied().unwrap_or(tail)
        } else {
            tail
        }
    }

    /// A prefix whose last nonzero row and last row unequal to `tail`, the
    /// [`Self::stored_tail`], are already known.
    pub(super) fn scanned(
        mut values: Vec<F128>,
        logical_len: usize,
        tail: F128,
        last_nonzero: Option<usize>,
        last_varying: Option<usize>,
    ) -> Self {
        let support_bound = if values.len() < logical_len && tail != ZERO {
            logical_len
        } else {
            last_nonzero.map_or(0, |last| last + 1)
        };
        values.truncate(last_varying.map_or(0, |last| last + 1));
        values.shrink_to_fit();
        Self::with_bounds(values, logical_len, support_bound, tail)
    }

    pub(super) fn with_bounds(
        values: Vec<F128>,
        logical_len: usize,
        support_bound: usize,
        tail: F128,
    ) -> Self {
        Self(Arc::new(ColumnStorage {
            values,
            logical_len,
            support_bound,
            tail,
            next: OnceLock::new(),
        }))
    }

    /// Folds each distinct column of `columns` at `challenge` once, in
    /// parallel. Kernels that share a column then read the cached successor
    /// when they bind, so they can run concurrently without folding twice.
    pub(super) fn fold_distinct<'a>(columns: impl IntoIterator<Item = &'a Self>, challenge: F128) {
        let mut seen = HashSet::new();
        let distinct: Vec<_> = (columns.into_iter())
            .filter(|column| seen.insert(Arc::as_ptr(&column.0)))
            .collect();
        let fold = |column: &&Self| {
            let _ = column.successor(challenge);
        };
        if (distinct.iter()).all(|column| column.0.logical_len <= 2 * SERIAL_ROWS) {
            distinct.iter().for_each(fold);
        } else {
            distinct.par_iter().for_each(fold);
        }
    }

    pub(super) fn prefix_len(&self) -> usize {
        self.0.values.len()
    }
    pub(super) fn value(&self, row: usize) -> F128 {
        self.0.values.get(row).copied().unwrap_or(self.0.tail)
    }

    pub(super) fn successor(&self, challenge: F128) -> Self {
        if let Some((cached_challenge, cached)) = self.0.next.get() {
            if *cached_challenge == challenge {
                return cached.clone();
            }
        }
        let logical_len = self.0.logical_len / 2;
        let _span = tracing::info_span!("mext.link.record.bind.dense").entered();
        let constant_prefix_end = self.0.values.len().div_ceil(2).min(logical_len);
        let fold = |pair: usize| {
            let low = self.value(2 * pair);
            low + fused::multiply(challenge, low + self.value(2 * pair + 1))
        };
        let values = if constant_prefix_end <= SERIAL_ROWS {
            (0..constant_prefix_end).map(fold).collect()
        } else {
            (0..constant_prefix_end).into_par_iter().map(fold).collect()
        };
        let support_bound = self.0.support_bound.div_ceil(2).min(logical_len);
        let folded = Self::with_bounds(values, logical_len, support_bound, self.0.tail);
        // Compute outside the OnceLock: no worker waits for a nested Rayon fold.
        let _ = self.0.next.set((challenge, folded.clone()));
        folded
    }
}
