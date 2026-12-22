//! Checked adjacent-row folds with disjoint chunk prefixes.

use jolt_field::F128;
use rayon::prelude::*;
use thiserror::Error;

/// Invalid row or chunk geometry for an in-place fold.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum DenseFoldError {
    #[error("fold storage {storage_len}, stride {stride}, prefix {prefix}, lanes {lanes} do not contain whole adjacent row pairs")]
    Geometry {
        storage_len: usize,
        stride: usize,
        prefix: usize,
        lanes: usize,
    },
    #[error("fold storage has {actual} entries, expected {expected}")]
    Length { expected: usize, actual: usize },
}

/// Geometry for binding adjacent rows into the first half of each chunk's
/// active prefix.
/// Callers join all chunk readers before compacting their output prefixes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseFoldPlan {
    storage_len: usize,
    stride: usize,
    prefix: usize,
    lanes: usize,
}

impl DenseFoldPlan {
    pub fn new(
        storage_len: usize,
        chunk_stride: usize,
        active_prefix: usize,
        lanes: usize,
    ) -> Result<Self, DenseFoldError> {
        let valid = lanes.checked_mul(2).is_some_and(|pair| {
            lanes > 0
                && storage_len > 0
                && chunk_stride > 0
                && active_prefix > 0
                && active_prefix <= chunk_stride
                && storage_len.is_multiple_of(chunk_stride)
                && active_prefix.is_multiple_of(pair)
        });
        if !valid {
            return Err(DenseFoldError::Geometry {
                storage_len,
                stride: chunk_stride,
                prefix: active_prefix,
                lanes,
            });
        }
        Ok(Self {
            storage_len,
            stride: chunk_stride,
            prefix: active_prefix,
            lanes,
        })
    }

    pub fn chunk_stride(self) -> usize {
        self.stride
    }

    pub fn active_prefix(self) -> usize {
        self.prefix
    }

    pub fn output_prefix(self) -> usize {
        self.prefix / 2
    }

    pub fn chunks(self) -> usize {
        self.storage_len / self.stride
    }

    pub fn output_len(self) -> usize {
        self.chunks() * self.output_prefix()
    }

    /// Bind one active prefix. Each write precedes the next unread row pair.
    /// `values` must contain the plan's complete active prefix.
    pub fn bind_chunk<F: Copy>(
        self,
        values: &mut [F],
        bind: impl Fn(F, F) -> F,
    ) -> Result<(), DenseFoldError> {
        if values.len() != self.prefix {
            return Err(DenseFoldError::Length {
                expected: self.prefix,
                actual: values.len(),
            });
        }
        self.bind_prefix(values, bind);
        Ok(())
    }

    pub(crate) fn bind_field_chunk<const N: usize>(
        self,
        values: &mut [F128],
        r: F128,
    ) -> Result<(), DenseFoldError> {
        if self.lanes != N || values.len() != self.prefix {
            return self.bind_chunk(values, |a, b| a + r * (a + b));
        }
        if N == 1 {
            crate::simd::fold(values, r);
        } else {
            let rows = values.as_chunks_mut::<N>().0;
            for i in 0..rows.len() / 2 {
                rows[i] = crate::simd::bind(rows[2 * i], rows[2 * i + 1], r);
            }
        }
        Ok(())
    }

    fn bind_prefix<F: Copy>(self, values: &mut [F], bind: impl Fn(F, F) -> F) {
        for row in 0..self.prefix / (2 * self.lanes) {
            for lane in 0..self.lanes {
                let output = row * self.lanes + lane;
                let low = values[2 * row * self.lanes + lane];
                let high = values[(2 * row + 1) * self.lanes + lane];
                values[output] = bind(low, high);
            }
        }
    }

    /// Gather already-bound chunk prefixes in order, retaining capacity.
    pub fn compact<F: Copy + Send + Sync>(self, values: &mut Vec<F>) -> Result<(), DenseFoldError> {
        if values.len() != self.storage_len {
            return Err(DenseFoldError::Length {
                expected: self.storage_len,
                actual: values.len(),
            });
        }
        if self.prefix == self.stride && self.chunks().is_power_of_two() && values.len() >= 1 << 16
        {
            self.compact_halves(values);
            values.truncate(self.output_len());
            return Ok(());
        }
        let output = self.output_prefix();
        for chunk in 1..self.chunks() {
            let start = chunk * self.stride;
            values.copy_within(start..start + output, chunk * output);
        }
        values.truncate(self.output_len());
        Ok(())
    }

    /// Each step reads a disjoint range and writes into chunks whose halves
    /// already moved in the preceding step.
    fn compact_halves<F: Copy + Send + Sync>(self, values: &mut [F]) {
        let half = self.output_prefix();
        let mut moved = 1;
        while moved < self.chunks() {
            let (done, rest) = values.split_at_mut(moved * self.stride);
            done[moved * half..]
                .par_chunks_mut(half)
                .zip(rest[..moved * self.stride].par_chunks_exact(self.stride))
                .for_each(|(to, from)| to.copy_from_slice(&from[..half]));
            moved *= 2;
        }
    }
}

/// Fold one low-first variable without allocating another field buffer.
///
/// `values` must contain a positive even number of elements. The caller
/// supplies the arithmetic (`bind`) so lease-bound fields can use this
/// traversal, and `bind` may execute concurrently across Rayon workers.
///
/// # Errors
/// Returns [`DenseFoldError::Geometry`] if `values` is empty or has an odd length.
pub fn fold_adjacent<F: Copy + Send + Sync>(
    values: &mut Vec<F>,
    bind: impl Fn(F, F) -> F + Sync,
) -> Result<(), DenseFoldError> {
    fold_adjacent_lanes::<1, _>(values, bind)
}

pub(crate) fn fold_adjacent_lanes<const LANES: usize, F: Copy + Send + Sync>(
    values: &mut Vec<F>,
    bind: impl Fn(F, F) -> F + Sync,
) -> Result<(), DenseFoldError> {
    fold_chunks::<LANES, _>(values, |plan, chunk| plan.bind_prefix(chunk, &bind))
}

pub(crate) fn fold_chunks<const LANES: usize, F: Copy + Send + Sync>(
    values: &mut Vec<F>,
    bind: impl Fn(DenseFoldPlan, &mut [F]) + Sync,
) -> Result<(), DenseFoldError> {
    let chunk = LANES
        .checked_mul(4096)
        .filter(|&chunk| chunk != 0 && values.len().is_multiple_of(chunk))
        .unwrap_or(values.len());
    let plan = DenseFoldPlan::new(values.len(), chunk, chunk, LANES)?;
    if plan.chunks() == 1 {
        bind(plan, values);
    } else {
        values
            .par_chunks_exact_mut(plan.chunk_stride())
            .for_each(|chunk| bind(plan, chunk));
    }
    plan.compact(values)
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "fixed valid fold geometry")]
    use super::{fold_adjacent, DenseFoldPlan};

    #[test]
    fn row_folds_and_compaction_preserve_column_order_and_capacity() {
        let mut values: Vec<_> = (0..96).collect();
        let capacity = values.capacity();
        let plan = DenseFoldPlan::new(values.len(), 24, 12, 3).unwrap();
        let expected: Vec<_> = values
            .as_chunks::<24>()
            .0
            .iter()
            .flat_map(|chunk| {
                chunk[..12]
                    .as_chunks::<6>()
                    .0
                    .iter()
                    .flat_map(|pair| (0..3).map(move |lane| pair[lane] + 7 * pair[3 + lane]))
            })
            .collect();
        for chunk in values.chunks_exact_mut(plan.chunk_stride()) {
            plan.bind_chunk(&mut chunk[..plan.active_prefix()], |low, high| {
                low + 7 * high
            })
            .unwrap();
        }
        plan.compact(&mut values).unwrap();
        assert_eq!(values, expected);
        assert_eq!(values.capacity(), capacity);
    }

    #[test]
    fn adjacent_fold_rejects_incomplete_pairs_and_handles_multiple_chunks() {
        for len in [0, 1, 3, 4097] {
            assert!(fold_adjacent(&mut vec![0; len], |low, high| low + high).is_err());
        }
        let mut values: Vec<_> = (0..1 << 16).collect();
        let expected: Vec<_> = values
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| pair[0] + 3 * pair[1])
            .collect();
        fold_adjacent(&mut values, |low, high| low + 3 * high).unwrap();
        assert_eq!(values, expected);
    }
}
