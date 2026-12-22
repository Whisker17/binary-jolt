//! Dense binary-field pair folds and quadratic coefficient accumulation.

use super::{merge, recipe, BinaryField};
use crate::fold::{fold_chunks, DenseFoldError, DenseFoldPlan};
use jolt_field::{Accumulator, F128Accumulator, F128};
use rayon::prelude::*;

const PAIRS_PER_CHUNK: usize = 1 << 11;

#[inline]
pub fn bind_pair(low: F128, high: F128, challenge: F128) -> F128 {
    let [constant, slope] = recipe::linear(&BinaryField, [low, high]);
    constant + challenge * slope
}

pub fn fold_adjacent(table: &mut Vec<F128>, challenge: F128) -> Result<(), DenseFoldError> {
    fold_chunks::<1, _>(table, |_, chunk| {
        crate::simd::fold(chunk, challenge);
    })
}

#[inline]
fn accumulate<const AT_ONE: bool>(
    sums: &mut [F128Accumulator; 3],
    left: [F128; 2],
    right: [F128; 2],
) {
    for (sum, term) in sums
        .iter_mut()
        .zip(recipe::bit_product(&BinaryField, left, right))
    {
        sum.fmadd(term.left, term.right);
    }
    if AT_ONE {
        sums[2].fmadd(left[1], right[1]);
    }
}

#[inline]
pub(crate) fn chunk_sums<const AT_ONE: bool>(
    left: &[F128],
    right: &[F128],
) -> [F128Accumulator; 3] {
    let mut sums = [F128Accumulator::default(); 3];
    #[cfg(all(target_arch = "x86_64", not(feature = "binary-mul-count")))]
    if let Some(values) = crate::simd::pair_sums::<AT_ONE>(left, right) {
        for (sum, value) in sums.iter_mut().zip(values) {
            sum.add(value);
        }
        return sums;
    }
    for (&left, &right) in left.as_chunks::<2>().0.iter().zip(right.as_chunks::<2>().0) {
        accumulate::<AT_ONE>(&mut sums, left, right);
    }
    sums
}

pub(crate) fn sums<const AT_ONE: bool>(
    left: &[F128],
    right: &[F128],
    chunk: usize,
) -> [F128Accumulator; 3] {
    left.par_chunks(chunk)
        .zip(right.par_chunks(chunk))
        .map(|(left, right)| chunk_sums::<AT_ONE>(left, right))
        .reduce(|| [F128Accumulator::default(); 3], merge)
}

pub(crate) fn bind_in_place_and_sum(
    left: &mut Vec<F128>,
    right: &mut Vec<F128>,
    r: F128,
    chunk: usize,
) -> Result<[F128Accumulator; 3], DenseFoldError> {
    if left.len() == 2 {
        fold_adjacent(left, r)?;
        fold_adjacent(right, r)?;
        return Ok([F128Accumulator::default(); 3]);
    }
    let plan = DenseFoldPlan::new(left.len(), chunk, chunk, 1)?;
    let sums = left
        .par_chunks_exact_mut(chunk)
        .zip(right.par_chunks_exact_mut(chunk))
        .map(|(left, right)| {
            crate::simd::fold(left, r);
            crate::simd::fold(right, r);
            chunk_sums::<false>(&left[..chunk / 2], &right[..chunk / 2])
        })
        .reduce(|| [F128Accumulator::default(); 3], merge);
    plan.compact(left)?;
    plan.compact(right)?;
    Ok(sums)
}

/// Accumulate the constant and leading coefficients, optionally binding the
/// preceding challenge into the two input tables first. The final bind has no
/// subsequent round message and returns two zeros.
/// Both tables must have the same length: either one terminal pair (two entries)
/// or a positive number of complete four-entry groups, in either binding mode.
pub fn pair_sums(
    left: &mut Vec<F128>,
    right: &mut Vec<F128>,
    bind: Option<F128>,
) -> Result<[F128; 2], DenseFoldError> {
    if right.len() != left.len() {
        return Err(DenseFoldError::Length {
            expected: left.len(),
            actual: right.len(),
        });
    }
    if left.len() != 2 && (left.is_empty() || !left.len().is_multiple_of(4)) {
        return Err(DenseFoldError::Geometry {
            storage_len: left.len(),
            stride: 4,
            prefix: 4,
            lanes: 2,
        });
    }
    let chunk = if left.len().is_multiple_of(2 * PAIRS_PER_CHUNK) {
        2 * PAIRS_PER_CHUNK
    } else {
        left.len()
    };
    let [constant, leading, _] = match bind {
        None => sums::<false>(left, right, chunk),
        Some(r) => bind_in_place_and_sum(left, right, r, chunk)?,
    };
    Ok([constant.reduce(), leading.reduce()])
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "valid pair-table fixtures")]

    use super::pair_sums;
    use crate::fold::DenseFoldError;
    use jolt_field::F128;

    #[test]
    fn pair_sums_accepts_whole_four_entry_groups_in_both_modes() {
        let one = F128::from_raw(1);
        for len in [4, 12, 4_100, 8_192] {
            for bind in [None, Some(F128::from_raw(19))] {
                let mut left: Vec<_> = (0..len).map(|i| F128::from_raw(i as u128 + 7)).collect();
                let mut right: Vec<_> = (0..len)
                    .map(|i| F128::from_raw(i as u128 * 17 + 3))
                    .collect();
                let expected = [&left, &right].map(|table| match bind {
                    None => table.clone(),
                    Some(r) => table
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|pair| (one + r) * pair[0] + r * pair[1])
                        .collect(),
                });
                let [constant, leading] = pair_sums(&mut left, &mut right, bind).unwrap();
                assert_eq!([&left, &right], expected.each_ref());
                let claim: F128 = left.iter().zip(&right).map(|(&a, &b)| a * b).sum();
                for node in [0, 1, 2, 3].map(F128::from_raw) {
                    let direct: F128 = left
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .zip(right.as_chunks::<2>().0.iter())
                        .map(|(a, b)| {
                            ((one + node) * a[0] + node * a[1])
                                * ((one + node) * b[0] + node * b[1])
                        })
                        .sum();
                    assert_eq!(
                        constant + node * (claim + leading + node * leading),
                        direct,
                        "length {len}, bind {bind:?}, node {node:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn pair_sums_rejects_incomplete_four_entry_groups_in_both_modes() {
        for len in [0, 1, 6, 4_102] {
            for bind in [None, Some(F128::from_raw(19))] {
                let mut left = vec![F128::from_raw(3); len];
                let mut right = vec![F128::from_raw(7); len];
                assert!(matches!(
                    pair_sums(&mut left, &mut right, bind),
                    Err(DenseFoldError::Geometry { storage_len, .. }) if storage_len == len
                ));
                assert_eq!(left, vec![F128::from_raw(3); len]);
                assert_eq!(right, vec![F128::from_raw(7); len]);
            }
        }
    }
}
