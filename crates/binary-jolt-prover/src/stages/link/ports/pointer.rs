//! Flat chunk-major pointer read tables over a port family's local lanes.

use super::tables::TableKey;
use super::{port, port_error};
use crate::stages::link::RecordPrepareError;
use binary_jolt_verifier::stages::link::pointer::PointerLayout;
use binary_jolt_verifier::stages::reduce::ports::{Functional, PortFamily, PortReads};
use jolt_field::{Zero, F128};
use std::collections::BTreeMap;

/// Flat chunk-major pointer read across all local lanes of one pointer column.
/// Active chunks are stored contiguously as `[digit * width + lane]`, with the
/// constant vector folded into the first active chunk when any chunk is active.
pub(super) struct PointerTable {
    bits: usize,
    width: usize,
    constant: Vec<F128>,
    chunks: Vec<(usize, usize, usize)>,
    digits: Vec<F128>,
}

impl PointerTable {
    pub(super) fn new(
        layout: &PointerLayout,
        key: &TableKey,
        family: &PortFamily,
        functional: Functional,
        reads: &BTreeMap<usize, PortReads>,
    ) -> Result<Self, RecordPrepareError> {
        let width = 1usize << key.width();
        let lane_reads: Vec<_> = (0..width)
            .map(|index| {
                let reads = (reads.get(&key.lane(index)))
                    .ok_or_else(|| port_error("a lane outside the cube"))?;
                let read = (reads.read(family, functional).map_err(port)?)
                    .ok_or_else(|| port_error("a pointer functional without a read"))?;
                Ok(read)
            })
            .collect::<Result<_, RecordPrepareError>>()?;
        let constants: Vec<F128> = lane_reads.iter().map(|read| read.constant()).collect();
        let mut chunks = Vec::new();
        let mut digits = Vec::new();
        for chunk in layout.chunks() {
            let active = lane_reads.iter().any(|read| {
                let weights = read.weights();
                chunk
                    .columns
                    .clone()
                    .any(|column| !weights.get(column).copied().unwrap_or_default().is_zero())
            });
            if !active {
                continue;
            }
            let radix = layout.radix(chunk);
            let offset = digits.len();
            let fold_constant = chunks.is_empty();
            digits.reserve(radix * width);
            for digit in 0..radix {
                let col_idx = digit
                    .checked_sub(layout.first_digit())
                    .map(|index| chunk.columns.start + index);
                for (lane, read) in lane_reads.iter().enumerate() {
                    let base = if fold_constant {
                        constants[lane]
                    } else {
                        F128::zero()
                    };
                    let weight = col_idx
                        .and_then(|column| read.weights().get(column).copied())
                        .unwrap_or_default();
                    digits.push(base + weight);
                }
            }
            chunks.push((chunk.bits.start, radix - 1, offset));
        }
        Ok(Self {
            bits: layout.bits(),
            width,
            constant: if chunks.is_empty() {
                constants
            } else {
                Vec::new()
            },
            chunks,
            digits,
        })
    }

    pub(super) fn bits(&self) -> usize {
        self.bits
    }

    /// Returns `(shift, mask, radix, dict)` when the pointer read depends on a
    /// single chunk whose radix fits in `u8` (`<= 256`), enabling dictionary storage.
    pub(super) fn single_chunk(&self) -> Option<(usize, usize, usize, &[F128])> {
        let &[(shift, mask, offset)] = self.chunks.as_slice() else {
            return None;
        };
        let radix = mask + 1;
        if radix > 256 || offset != 0 || self.digits.len() != radix * self.width {
            return None;
        }
        Some((shift, mask, radix, &self.digits))
    }

    /// Returns the constant lane row when the pointer read touches no chunks.
    pub(super) fn constant_row(&self) -> Option<&[F128]> {
        self.chunks.is_empty().then_some(self.constant.as_slice())
    }

    /// Iterates active chunks as `(shift, mask, radix, dict)` in layout order,
    /// with `dict` stored digit-major (`radix * width` entries) and the read's
    /// constant folded once into the first active chunk.
    pub(super) fn chunks(&self) -> impl ExactSizeIterator<Item = (usize, usize, usize, &[F128])> {
        self.chunks.iter().map(|&(shift, mask, offset)| {
            let radix = mask + 1;
            let len = radix * self.width;
            (shift, mask, radix, &self.digits[offset..offset + len])
        })
    }

    #[inline]
    pub(super) fn fill(&self, value: usize, lanes: &mut [F128]) -> Result<(), RecordPrepareError> {
        if value >> self.bits != 0 {
            return Err(port_error("a pointer outside its layout"));
        }
        match self.chunks.as_slice() {
            [] => lanes.copy_from_slice(&self.constant),
            &[(shift, mask, offset)] => {
                let start = offset + ((value >> shift) & mask) * self.width;
                lanes.copy_from_slice(&self.digits[start..start + self.width]);
            }
            chunks if self.width == 1 => {
                let mut sum = F128::zero();
                for &(shift, mask, offset) in chunks {
                    sum += self.digits[offset + ((value >> shift) & mask)];
                }
                lanes[0] = sum;
            }
            [(shift0, mask0, offset0), rest @ ..] => {
                let start0 = offset0 + ((value >> shift0) & mask0) * self.width;
                lanes.copy_from_slice(&self.digits[start0..start0 + self.width]);
                for &(shift, mask, offset) in rest {
                    let start = offset + ((value >> shift) & mask) * self.width;
                    for (dst, &src) in lanes
                        .iter_mut()
                        .zip(&self.digits[start..start + self.width])
                    {
                        *dst += src;
                    }
                }
            }
        }
        Ok(())
    }
}
