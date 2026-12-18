//! Checked byte geometry for weighted projections of packed bit rows.

use thiserror::Error;

/// Invalid width or scratch storage for a packed projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum PackedError {
    #[error("packed row width {bits} cannot be represented")]
    Width { bits: usize },
    #[error("packed projection requires {expected} byte buckets, received {actual}")]
    Scratch { expected: usize, actual: usize },
}

/// Low-bit-first byte positions and bounded scratch for one packed row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BytePlan {
    row_bytes: usize,
    scratch_entries: usize,
}

impl BytePlan {
    /// Checks the positive bit width and the number of histogram entries.
    pub fn new(bits: usize) -> Result<Self, PackedError> {
        let row_bytes = bits.div_ceil(8);
        let scratch_entries = row_bytes
            .checked_mul(256)
            .filter(|_| bits != 0)
            .ok_or(PackedError::Width { bits })?;
        Ok(Self {
            row_bytes,
            scratch_entries,
        })
    }

    pub fn row_bytes(self) -> usize {
        self.row_bytes
    }

    /// Histogram elements per worker, including the unused zero bucket.
    pub fn scratch_entries(self) -> usize {
        self.scratch_entries
    }

    /// Borrows exactly one histogram for each byte position, retaining sums.
    pub fn buckets<A>(self, positions: &mut [[A; 256]]) -> Result<ByteBuckets<'_, A>, PackedError> {
        if positions.len() != self.row_bytes {
            return Err(PackedError::Scratch {
                expected: self.row_bytes,
                actual: positions.len(),
            });
        }
        Ok(ByteBuckets { positions })
    }
}

/// Byte-indexed accumulation with arithmetic supplied by the field context.
pub struct ByteBuckets<'a, A> {
    positions: &'a mut [[A; 256]],
}

impl<A> ByteBuckets<'_, A> {
    /// Adds the row weight to each nonzero byte's bucket. The byte reader
    /// supplies a zero-padded final byte when the bit width is below eight.
    #[inline]
    #[expect(clippy::indexing_slicing, reason = "u8 values index a 256-entry array")]
    pub fn add_row<W: Copy>(
        &mut self,
        weight: W,
        mut read: impl FnMut(usize) -> u8,
        mut add: impl FnMut(&mut A, W),
    ) {
        for (position, buckets) in self.positions.iter_mut().enumerate() {
            let value = read(position);
            if value != 0 {
                add(&mut buckets[usize::from(value)], weight);
            }
        }
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "test fixtures use bounded checked geometry"
)]
mod tests {
    use super::{BytePlan, PackedError};

    #[test]
    fn projection_matches_independent_weighted_bits_for_partial_bytes() {
        for width in [1, 2, 4, 8, 13, 64, 129] {
            let plan = BytePlan::new(width).unwrap();
            let mut buckets = vec![[0u64; 256]; plan.row_bytes()];
            let rows = [0_u128, u128::MAX, 0x1ab01];
            for (row, &word) in rows.iter().enumerate() {
                plan.buckets(&mut buckets).unwrap().add_row(
                    row as u64 + 1,
                    |position| {
                        let shift = 8 * position;
                        let byte = if shift < 128 {
                            (word >> shift) as u8
                        } else {
                            0
                        };
                        let bits = (width - shift).min(8);
                        byte & (u8::MAX >> (8 - bits))
                    },
                    |bucket, weight| *bucket += weight,
                );
            }
            for bit in 0..width {
                let projected: u64 = buckets[bit / 8]
                    .iter()
                    .enumerate()
                    .filter(|&(byte, _)| byte >> (bit % 8) & 1 == 1)
                    .map(|(_, &sum)| sum)
                    .sum();
                let expected: u64 = rows
                    .iter()
                    .enumerate()
                    .filter(|&(_, &word)| bit < 128 && word >> bit & 1 == 1)
                    .map(|(row, _)| row as u64 + 1)
                    .sum();
                assert_eq!(projected, expected);
            }
            assert_eq!(plan.scratch_entries(), 256 * width.div_ceil(8));
        }
    }

    #[test]
    fn projection_rejects_invalid_geometry_before_reading() {
        assert_eq!(BytePlan::new(0), Err(PackedError::Width { bits: 0 }));
        assert!(BytePlan::new(usize::MAX).is_err());
        let plan = BytePlan::new(9).unwrap();
        assert!(plan.buckets(&mut [[0; 256]; 1]).is_err());
    }
}
