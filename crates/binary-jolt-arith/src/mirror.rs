//! The mirror test of one-hotness (`docs/book/src/protocol/piop.md`, "One-hot chunks").
//!
//! For a vector `e` of length `2^k`, `f_e(X) = Σ_v e_v·eq(X, v)` is its
//! multilinear extension, low variable first: bit `h` of `v` is coordinate
//! `h`, and `eq(X, v) = Π_h (X_h if v_h = 1 else 1 + X_h)`. The one-hot identity: over a
//! field of characteristic 2, `f_e(X)·f_e(1 + X) = Π_h X_h(1 + X_h)` as
//! polynomials exactly when `e` is the indicator of one index. At a random
//! point the two sides differ, for a table that is not one-hot, except with
//! probability `2k/|F|`.
//!
//! A chunk that stores `e_1, …, e_{2^k−1}` and sets `e_0 = 1 + Σ_{v≥1} e_v`
//! uses [`DigitZero::Affine`]; a full array that stores `e_0` uses
//! [`DigitZero::Stored`]. Both evaluate the full vector's extension. These
//! are reference evaluators, `O(k·2^k)` multiplications per table, never
//! called from a hot loop.

use crate::layout::{BitsRow, Chunk, ChunkError};
use jolt_field::F128;
use thiserror::Error;

/// How a table supplies digit zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DigitZero {
    /// The table has all `2^k` entries.
    Stored,
    /// The table has the `2^k − 1` entries of digits `1..2^k`; digit zero is
    /// `1 + Σ_{v≥1} e_v`.
    Affine,
}

impl DigitZero {
    /// An affine one-bit digit is (1 + b, b) for a committed bit b, which is one-hot for
    /// every b, so it needs no mirror test.
    pub const fn needs_mirror(self, bits: u8) -> bool {
        !matches!((self, bits), (Self::Affine, 1))
    }
}

/// A table whose length does not fit the point.
#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum MirrorError {
    #[error("a table of {entries} entries does not fit a point of {variables} coordinates ({zero:?} digit zero)")]
    Dimension {
        entries: usize,
        variables: usize,
        zero: DigitZero,
    },
}

const ONE: F128 = F128::from_raw(1);

/// `Π_h r_h·(1 + r_h)`, the right side of the one-hot identity at `point`; one for the
/// empty point.
#[inline]
pub fn mirror_target(point: &[F128]) -> F128 {
    point
        .iter()
        .fold(ONE, |product, &r| product * r * (ONE + r))
}

/// `[eq(point, v), eq(1 + point, v)]`; `eq(1 + X, v) = eq(X, v̄)`.
#[inline]
fn eq_pair(point: &[F128], v: usize) -> [F128; 2] {
    point
        .iter()
        .enumerate()
        .fold([ONE, ONE], |[eq, flip], (h, &r)| {
            if (v >> h) & 1 == 1 {
                [eq * r, flip * (ONE + r)]
            } else {
                [eq * (ONE + r), flip * r]
            }
        })
}

/// `[f_e(point), f_e(1 + point)]` for the full table `e` that `table` gives
/// under `zero`. Returns `Dimension` unless `table` has `2^k` entries
/// (`Stored`) or `2^k − 1` (`Affine`), `k = point.len()`.
pub fn mirror_pair(
    table: &[F128],
    point: &[F128],
    zero: DigitZero,
) -> Result<[F128; 2], MirrorError> {
    let error = MirrorError::Dimension {
        entries: table.len(),
        variables: point.len(),
        zero,
    };
    let size = u32::try_from(point.len())
        .ok()
        .and_then(|k| 1_usize.checked_shl(k))
        .ok_or(error)?;
    match zero {
        DigitZero::Stored => {
            if table.len() != size {
                return Err(error);
            }
            Ok(table
                .iter()
                .enumerate()
                .fold([F128::from_raw(0); 2], |[value, flip], (v, &e)| {
                    let [eq, eq_flip] = eq_pair(point, v);
                    [value + e * eq, flip + e * eq_flip]
                }))
        }
        DigitZero::Affine => {
            if table.len() + 1 != size {
                return Err(error);
            }
            let [zero_eq, zero_flip] = eq_pair(point, 0);
            Ok(table.iter().enumerate().fold(
                [zero_eq, zero_flip],
                |[value, flip], (offset, &e)| {
                    let [eq, eq_flip] = eq_pair(point, offset + 1);
                    [value + e * (eq + zero_eq), flip + e * (eq_flip + zero_flip)]
                },
            ))
        }
    }
}

/// `f_e(point)·f_e(1 + point) + Π_h r_h(1 + r_h)`: zero for a one-hot table,
/// and for any other table zero only with probability `2k/|F|` over a
/// uniform point. Errors as [`mirror_pair`].
pub fn mirror_residual(
    table: &[F128],
    point: &[F128],
    zero: DigitZero,
) -> Result<F128, MirrorError> {
    let [value, flip] = mirror_pair(table, point, zero)?;
    Ok(value * flip + mirror_target(point))
}

impl Chunk {
    /// The mirror residual `f(r)·f(1 + r) + Π_h r_h(1 + r_h)` of this chunk on
    /// one row, with `f` the `chunk` form over the stored indicators (affine
    /// digit zero). `r` has one coordinate per digit bit; another length is
    /// `PointDimension`. `row` is the sheet containing this chunk.
    pub fn mirror_residual(self, row: &BitsRow, r: &[F128]) -> Result<F128, ChunkError> {
        if r.len() != usize::from(self.bits()) {
            return Err(ChunkError::PointDimension {
                coordinates: r.len(),
                bits: self.bits(),
            });
        }
        let stored = self.stored(row);
        let mut table = [F128::from_raw(0); 63];
        for (k, slot) in table.iter_mut().enumerate() {
            *slot = F128::from_raw(u128::from((stored >> k) & 1));
        }
        let table = table.get(..self.indicators()).unwrap_or(&[]);
        mirror_residual(table, r, DigitZero::Affine).map_err(|_| ChunkError::PointDimension {
            coordinates: r.len(),
            bits: self.bits(),
        })
    }
}

#[cfg(test)]
#[expect(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    reason = "test assertions use checked fixtures and panic on failure"
)]
mod tests;
