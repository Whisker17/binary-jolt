//! Mixed-radix addition for one bigint record pointer and a public lane offset.

use super::{failure, records::RecordShape};
use crate::points::equality_table;
use crate::stages::link::pointer::shifted::shifted_digit;
use binary_jolt_arith::family::pointer::MAX_CHUNK_BITS;
use jolt_field::{One, Zero, F128};
use jolt_verifier::VerifierError;
use std::ops::Range;

/// Chunk equality tables at the router cycle point, lowest chunk first.
pub struct OffsetFactor {
    chunks: Vec<Chunk>,
    cycles: usize,
    indicators: usize,
}

struct Chunk {
    equality: Vec<F128>,
    indicators: Range<usize>,
}

/// The carry matrix for one chunk and one offset digit.
#[derive(Clone, Copy)]
struct CarryChunk<'a> {
    chunk: &'a Chunk,
    offset_digit: usize,
}

/// A linear read for one matrix entry, with digit zero reconstructed affinely.
#[derive(Clone, Copy)]
pub struct CarryRead<'a> {
    chunk: &'a Chunk,
    shift: usize,
    outgoing: usize,
}

impl OffsetFactor {
    pub fn new(shape: &RecordShape, r_3: &[F128]) -> Result<Self, VerifierError> {
        let mut indicators = 0;
        let mut chunks = Vec::with_capacity(shape.digits().len());
        for point in shape.split(r_3)? {
            if point.len() > MAX_CHUNK_BITS as usize {
                return Err(failure("an offset pointer digit is too wide"));
            }
            let equality = equality_table(point).map_err(|error| failure(error.to_string()))?;
            let end = indicators + equality.len() - 1;
            chunks.push(Chunk {
                equality,
                indicators: indicators..end,
            });
            indicators = end;
        }
        Ok(Self {
            chunks,
            cycles: 1 << shape.log_T(),
            indicators,
        })
    }

    /// Yields the matrices for `offset`, or `None` when every possible addition overflows.
    fn chunks(&self, offset: usize) -> Option<impl Iterator<Item = CarryChunk<'_>>> {
        if offset >= self.cycles {
            return None;
        }
        let mut rest = offset;
        Some(self.chunks.iter().map(move |chunk| {
            let radix = chunk.equality.len();
            let offset_digit = rest % radix;
            rest /= radix;
            CarryChunk {
                chunk,
                offset_digit,
            }
        }))
    }

    /// Evaluates `Φ_offset` on the committed indicator values at the record point.
    /// Only the carry-out-zero state contributes, which discards wrapping pointers.
    pub fn evaluate(&self, offset: usize, committed: &[F128]) -> Result<F128, VerifierError> {
        if self.indicators != committed.len() {
            return Err(failure("an offset pointer needs every committed indicator"));
        }
        let Some(chunks) = self.chunks(offset) else {
            return Ok(F128::zero());
        };
        let mut no_carry = F128::one();
        let mut carry = F128::zero();
        for chunk in chunks {
            let stored = committed
                .get(chunk.chunk.indicators.clone())
                .ok_or_else(|| failure("an offset pointer chunk is missing indicators"))?;
            let [[stay, set], [clear, keep]] = chunk.evaluate(stored);
            (no_carry, carry) = (
                no_carry * stay + carry * clear,
                no_carry * set + carry * keep,
            );
        }
        Ok(no_carry)
    }

    /// Expands the carry paths as products of nonzero linear reads, with coefficient one.
    pub fn products(&self, offset: usize) -> Vec<Vec<CarryRead<'_>>> {
        let Some(chunks) = self.chunks(offset) else {
            return Vec::new();
        };
        let mut no_carry = vec![Vec::new()];
        let mut carry = Vec::new();
        for chunk in chunks {
            let [stay, set] = chunk.reads(false);
            let [clear, keep] = chunk.reads(true);
            let extend_paths = |left: Option<_>, right: Option<_>| {
                [(&no_carry, left), (&carry, right)]
                    .into_iter()
                    .filter_map(|(paths, read)| read.map(|read| (paths, read)))
                    .flat_map(|(paths, read)| {
                        paths.iter().map(move |path| {
                            let mut path: Vec<_> = path.clone();
                            path.push(read);
                            path
                        })
                    })
                    .collect()
            };
            let next_no_carry = extend_paths(stay, clear);
            carry = extend_paths(set, keep);
            no_carry = next_no_carry;
        }
        no_carry
    }
}

impl<'a> CarryChunk<'a> {
    /// The reads for outgoing carry zero and one, omitting structurally zero entries.
    fn reads(self, incoming: bool) -> [Option<CarryRead<'a>>; 2] {
        let shift = self.offset_digit + usize::from(incoming);
        let read = |outgoing| CarryRead {
            chunk: self.chunk,
            shift,
            outgoing,
        };
        [
            (shift < self.chunk.equality.len()).then_some(read(0)),
            (shift != 0).then_some(read(1)),
        ]
    }

    fn evaluate(self, stored: &[F128]) -> [[F128; 2]; 2] {
        let zero = F128::one() + stored.iter().copied().sum::<F128>();
        let indicators = std::iter::once(zero).chain(stored.iter().copied());
        [false, true].map(|incoming| {
            let [without, with] = self.reads(incoming);
            [without, with].map(|read| {
                read.map_or_else(F128::zero, |read| {
                    indicators
                        .clone()
                        .enumerate()
                        .map(|(digit, indicator)| read.at_digit(digit) * indicator)
                        .sum()
                })
            })
        })
    }
}

impl CarryRead<'_> {
    /// First indicator column, digit shift and outgoing carry.
    /// Identical keys within one pointer factor share a prover table.
    pub fn key(self) -> (usize, usize, usize) {
        (self.chunk.indicators.start, self.shift, self.outgoing)
    }

    /// The raw indicator columns of this chunk, in nonzero-digit order.
    pub fn columns(self) -> Range<usize> {
        self.chunk.indicators.clone()
    }

    /// The read on a Boolean one-hot digit, including the virtual digit zero.
    pub fn at_digit(self, digit: usize) -> F128 {
        shifted_digit(&self.chunk.equality, digit, self.shift, self.outgoing)
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::indexing_slicing,
        clippy::unwrap_used,
        reason = "dense test oracle uses bounded digit and indicator indices"
    )]

    use super::*;
    use crate::points::eq_index;

    fn cycle_point(log_T: usize) -> Vec<F128> {
        (1..=log_T)
            .map(|index| {
                F128::from_raw(
                    (index as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835),
                )
            })
            .collect()
    }

    #[test]
    fn carries_match_dense_offset_on_multihot_and_non_boolean_indicators() {
        for widths in [
            vec![1],
            vec![1, 1],
            vec![2, 1, 2],
            vec![3, 3, 1],
            vec![2, 3, 4],
        ] {
            let log_T = widths.iter().sum();
            let limit = 1_usize << log_T;
            let point = cycle_point(log_T);
            let shape = RecordShape::new(0, 1, widths.clone(), log_T).unwrap();
            let factor = OffsetFactor::new(&shape, &point).unwrap();
            for seed in [0, 1, 37] {
                let chunks = widths
                    .iter()
                    .enumerate()
                    .map(|(chunk, width)| {
                        (1..1 << width)
                            .map(|digit| {
                                let value = if seed == 0 {
                                    usize::from(!(digit + chunk).is_multiple_of(3))
                                } else {
                                    digit * seed + chunk * 7 + 2
                                };
                                F128::from_raw(value as u128)
                            })
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>();
                let stored = chunks.iter().flatten().copied().collect::<Vec<_>>();
                let indicator_product = |cycle| {
                    let mut rest = cycle;
                    chunks
                        .iter()
                        .map(|indicators| {
                            let radix = indicators.len() + 1;
                            let digit = rest % radix;
                            rest /= radix;
                            if digit == 0 {
                                F128::one() + indicators.iter().copied().sum::<F128>()
                            } else {
                                indicators[digit - 1]
                            }
                        })
                        .product::<F128>()
                };
                for offset in 0..=18 {
                    let want = (0..limit.saturating_sub(offset))
                        .map(|cycle| {
                            indicator_product(cycle) * eq_index(&point, cycle + offset).unwrap()
                        })
                        .sum::<F128>();
                    assert_eq!(factor.evaluate(offset, &stored).unwrap(), want);
                    let from_products = factor
                        .products(offset)
                        .into_iter()
                        .map(|path| {
                            path.into_iter()
                                .map(|read| {
                                    stored[read.columns()].iter().enumerate().fold(
                                        read.at_digit(0),
                                        |sum, (column, &value)| {
                                            sum + (read.at_digit(0) + read.at_digit(column + 1))
                                                * value
                                        },
                                    )
                                })
                                .product::<F128>()
                        })
                        .sum::<F128>();
                    assert_eq!(from_products, want);
                }
            }
        }
    }

    #[test]
    fn one_hot_offset_drops_overflow_and_carries_through_middle_chunks() {
        let point = cycle_point(7);
        let shape = RecordShape::new(0, 1, vec![3, 3, 1], point.len()).unwrap();
        let factor = OffsetFactor::new(&shape, &point).unwrap();
        for cycle in [0, 7, 8, 15, 63, 64, 126, 127] {
            let indicators = (1..8)
                .map(|value| value == cycle % 8)
                .chain((1..8).map(|value| value == (cycle / 8) % 8))
                .chain(std::iter::once(cycle >= 64))
                .map(|bit| F128::from_raw(u128::from(bit)))
                .collect::<Vec<_>>();
            for offset in 0..=18 {
                let target = cycle + offset;
                let want = if target < 128 {
                    eq_index(&point, target).unwrap()
                } else {
                    F128::zero()
                };
                assert_eq!(factor.evaluate(offset, &indicators).unwrap(), want);
            }
        }
    }
}
