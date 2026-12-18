use super::{AuxRead, PointerChunk, PointerError, PointerLayout};
use crate::points::{PointsError, WordLift};
use binary_jolt_arith::{Layout, WORD_BYTES};
use jolt_field::{Field, One, Zero, F128};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub(crate) struct PointerScalar {
    reads: Vec<AuxRead>,
    plan: ScalarPlan,
}

/// One chunk's read indices and its public addend digit.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct DigitReads {
    pub(crate) addend: usize,
    pub(crate) generate: Option<usize>,
    pub(crate) propagate: Option<usize>,
    pub(crate) word: Option<usize>,
    pub(crate) word_delta: Option<usize>,
}

/// The word whose lift is digit `digit`'s coefficient in a chunk's byte-address
/// read: the chunk's bits of `digit + addend`, plus those of the sum with an
/// incoming carry when `delta`.
pub(crate) fn address_word(chunk: &PointerChunk, addend: usize, digit: usize, delta: bool) -> u64 {
    let mask = (1_usize << chunk.bits.len()) - 1;
    let bits = |carry| {
        (((digit + addend + carry) & mask) as u64)
            << (WORD_BYTES.ilog2() as usize + chunk.bits.start)
    };
    if delta {
        bits(1) ^ bits(0)
    } else {
        bits(0)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ScalarPlan {
    digits: Arc<[DigitReads]>,
    count: usize,
}

impl ScalarPlan {
    /// Final carry of `A + last_offset`. Admission checks `last_offset < K`.
    pub(crate) fn bounds(layout: &PointerLayout, last_offset: usize) -> Result<Self, PointerError> {
        if last_offset >> layout.bits() != 0 {
            return Err(PointsError::Index {
                index: last_offset,
                variables: layout.bits(),
            }
            .into());
        }
        Ok(Self::new(layout, last_offset as u64, false))
    }

    /// Chunk reads for the lift of `LowestAddress + 8 * A` at the word bit point.
    pub(crate) fn byte_address(layout: &PointerLayout, ram: &Layout) -> Result<Self, PointerError> {
        if layout.bits() != ram.log_K_ram() {
            return Err(PointerError::Dimension {
                expected: ram.log_K_ram(),
                actual: layout.bits(),
            });
        }
        Ok(Self::new(layout, ram.lowest_address() / WORD_BYTES, true))
    }

    fn new(layout: &PointerLayout, addend: u64, address: bool) -> Self {
        let mut count = 0;
        let mut next = || {
            let index = count;
            count += 1;
            index
        };
        let mut carry = false;
        let digits = layout
            .chunks()
            .iter()
            .map(|chunk| {
                let mask = layout.radix(chunk) - 1;
                let addend = ((addend >> chunk.bits.start) & mask as u64) as usize;
                let digit = DigitReads {
                    addend,
                    generate: (addend != 0).then(&mut next),
                    propagate: carry.then(&mut next),
                    word: address.then(&mut next),
                    word_delta: (address && carry).then(&mut next),
                };
                carry |= addend != 0;
                digit
            })
            .collect();
        Self { digits, count }
    }

    #[expect(
        clippy::indexing_slicing,
        reason = "chunk_lifts has length radix = mask + 1 and cols = radix - first_digit"
    )]
    pub(crate) fn bind(
        &self,
        layout: &PointerLayout,
        lift: Option<&WordLift<F128>>,
    ) -> Result<PointerScalar, PointerError> {
        let mut reads = Vec::with_capacity(self.count);
        let affine = layout.is_affine();
        let first_digit = layout.first_digit();
        for (index, (chunk, digit)) in layout.chunks().iter().zip(self.digits()).enumerate() {
            let radix = layout.radix(chunk);
            let cols = chunk.columns.len();
            if digit.generate.is_some() {
                let mut weights = F128::zeroed_vec(cols);
                let start = (radix - digit.addend).saturating_sub(first_digit);
                if start < cols {
                    weights[start..].fill(F128::one());
                }
                reads.push(AuxRead::from_digit_weights(
                    layout,
                    (index, chunk),
                    Arc::new(weights),
                    F128::zero(),
                )?);
            }
            if digit.propagate.is_some() {
                let target = radix - 1 - digit.addend;
                let (weights, constant) = if affine && target == 0 {
                    (vec![F128::one(); cols], F128::one())
                } else {
                    let mut weights = F128::zeroed_vec(cols);
                    if target >= first_digit && target - first_digit < cols {
                        weights[target - first_digit] = F128::one();
                    }
                    (weights, F128::zero())
                };
                reads.push(AuxRead::from_digit_weights(
                    layout,
                    (index, chunk),
                    Arc::new(weights),
                    constant,
                )?);
            }
            if let Some(lift) = lift {
                let bit_start = WORD_BYTES.ilog2() as usize + chunk.bits.start;
                let bit_weights = lift.weights();
                let mut chunk_lifts = F128::zeroed_vec(radix);
                for b in 0..chunk.bits.len() {
                    let w = bit_weights.get(bit_start + b).copied().unwrap_or_default();
                    let half = 1usize << b;
                    let (lo, hi) = chunk_lifts[..2 * half].split_at_mut(half);
                    for (dst, &src) in hi.iter_mut().zip(lo.iter()) {
                        *dst = src + w;
                    }
                }
                let mask = radix - 1;
                let addend = digit.addend;
                let constant = if affine {
                    chunk_lifts[addend & mask]
                } else {
                    F128::zero()
                };
                let mut weights = Vec::with_capacity(cols);
                for d in 0..cols {
                    weights.push(chunk_lifts[(d + first_digit + addend) & mask] + constant);
                }
                reads.push(AuxRead::from_digit_weights(
                    layout,
                    (index, chunk),
                    Arc::new(weights),
                    constant,
                )?);
                if digit.word_delta.is_some() {
                    let delta_constant = if affine {
                        chunk_lifts[(addend + 1) & mask] + chunk_lifts[addend & mask]
                    } else {
                        F128::zero()
                    };
                    let mut delta_weights = Vec::with_capacity(cols);
                    for d in 0..cols {
                        let base = d + first_digit + addend;
                        delta_weights.push(
                            chunk_lifts[(base + 1) & mask]
                                + chunk_lifts[base & mask]
                                + delta_constant,
                        );
                    }
                    reads.push(AuxRead::from_digit_weights(
                        layout,
                        (index, chunk),
                        Arc::new(delta_weights),
                        delta_constant,
                    )?);
                }
            }
        }
        Ok(PointerScalar {
            reads,
            plan: self.clone(),
        })
    }

    pub(crate) fn digits(&self) -> &[DigitReads] {
        &self.digits
    }

    /// Each generating chunk followed by the propagate factors of its suffix.
    /// `compile` gives every chunk after a generator a propagate read.
    pub(crate) fn carry_factors(
        &self,
    ) -> impl Iterator<Item = impl Iterator<Item = (usize, bool, usize)> + '_> + '_ {
        self.digits.iter().enumerate().filter_map(|(chunk, digit)| {
            let _ = digit.generate?;
            let later = self.digits.get(chunk + 1..)?;
            let propagate = (chunk + 1..)
                .zip(later)
                .map(|(index, digit)| (index, false, digit.addend));
            Some(std::iter::once((chunk, true, digit.addend)).chain(propagate))
        })
    }
}

impl PointerScalar {
    #[cfg(test)]
    pub(crate) fn bounds(layout: &PointerLayout, last_offset: usize) -> Result<Self, PointerError> {
        ScalarPlan::bounds(layout, last_offset)?.bind(layout, None)
    }

    #[cfg(test)]
    pub(crate) fn byte_address(
        layout: &PointerLayout,
        ram: &Layout,
        point: &[F128],
    ) -> Result<Self, PointerError> {
        let lift = WordLift::new(point)?;
        ScalarPlan::byte_address(layout, ram)?.bind(layout, Some(&lift))
    }

    pub(crate) fn reads(&self) -> &[AuxRead] {
        &self.reads
    }

    pub(crate) fn digits(&self) -> &[DigitReads] {
        self.plan.digits()
    }
}

#[cfg(test)]
#[path = "scalar_tests.rs"]
pub(super) mod tests;
