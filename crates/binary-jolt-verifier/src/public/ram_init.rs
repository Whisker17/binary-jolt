//! Public initial RAM words: the statement's inputs, and a public program's image.
//! A committed image is reduced by batch `memory.image` instead.

use crate::commitment::BitsCommitmentScheme;
use crate::points::{self, PointsError, WordLift};
use crate::statement::CheckedInputs;
use jolt_field::{JoltField, F128};

/// Evaluates canonical public input words with two split address tables.
pub fn evaluate<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    a_ram: &[F128],
    r_bit: &[F128],
) -> Result<F128, PointsError> {
    evaluate_words(checked, checked.input_words(), a_ram, r_bit)
}

/// Evaluates increasing nonzero RAM words, indexed from the lowest address.
pub fn evaluate_words<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    words: &[(u64, u64)],
    a_ram: &[F128],
    r_bit: &[F128],
) -> Result<F128, PointsError> {
    InputEvaluation::new(checked, words.len(), a_ram, r_bit)?.evaluate(words)
}

/// Reusable word lift and split address weights for public RAM words.
pub struct InputEvaluation<F: JoltField> {
    lift: WordLift<F>,
    address: SplitAddressWeights<F>,
}

pub(super) struct SplitAddressWeights<F: JoltField> {
    low: Vec<F>,
    high: Vec<F>,
    split: usize,
    variables: usize,
}

impl<F: JoltField> InputEvaluation<F> {
    /// Checks the RAM and six-bit point dimensions before preparing the shared weights;
    /// `words` sizes the lift tables.
    pub fn new<S: BitsCommitmentScheme>(
        checked: &CheckedInputs<'_, S>,
        words: usize,
        a_ram: &[F],
        r_bit: &[F],
    ) -> Result<Self, PointsError> {
        if a_ram.len() != checked.log_K_ram() {
            return Err(PointsError::Dimension {
                expected: checked.log_K_ram(),
                actual: a_ram.len(),
            });
        }
        Ok(Self {
            lift: WordLift::new_for_words(r_bit, words)?,
            address: SplitAddressWeights::new(a_ram)?,
        })
    }

    /// Sums the weighted words, returning the first out-of-domain index in slice order.
    #[inline]
    pub fn evaluate(&self, words: &[(u64, u64)]) -> Result<F, PointsError> {
        if words.is_empty() {
            return Ok(F::zero());
        }
        let low = self.address.low.as_slice();
        let high = self.address.high.as_slice();
        let lift = &self.lift;
        let split = self.address.split;
        let variables = self.address.variables;
        let mask = low.len() - 1;
        let mut value = F::zero();
        let mut block_sum = F::zero();
        let mut block = None;
        for &(index, word) in words {
            let index = usize::try_from(index).map_err(|_| PointsError::Index {
                index: usize::MAX,
                variables,
            })?;
            let left = low
                .get(index & mask)
                .ok_or(PointsError::Index { index, variables })?;
            let high_index = index >> split;
            if !matches!(block, Some((current, _)) if current == high_index) {
                let weight = high
                    .get(high_index)
                    .ok_or(PointsError::Index { index, variables })?;
                if let Some((_, previous_weight)) = block.replace((high_index, weight)) {
                    value += *previous_weight * block_sum;
                    block_sum = F::zero();
                }
            }
            block_sum += *left * lift.evaluate(word);
        }
        if let Some((_, weight)) = block {
            value += *weight * block_sum;
        }
        Ok(value)
    }
}

impl<F: JoltField> SplitAddressWeights<F> {
    pub(super) fn new(address: &[F]) -> Result<Self, PointsError> {
        let (low, high) = points::split_eq_tables(address)?;
        Ok(Self {
            low,
            high,
            split: address.len() / 2,
            variables: address.len(),
        })
    }

    /// Contracts contiguous words a low-address block at a time. The high weight
    /// is constant within a block and multiplies its sum only once.
    pub(super) fn segment(
        &self,
        mut start: usize,
        mut words: &[u64],
        lift: &WordLift<F>,
    ) -> Result<F, PointsError> {
        let mut value = F::zero();
        let mask = self.low.len() - 1;
        while !words.is_empty() {
            let error = || PointsError::Index {
                index: start,
                variables: self.variables,
            };
            let low = self.low.get(start & mask..).ok_or_else(error)?;
            let high = self.high.get(start >> self.split).ok_or_else(error)?;
            let count = words.len().min(low.len());
            let (block, remaining) = words.split_at(count);
            let sum = lift.weighted_sum(block, low);
            value += *high * sum;
            start = start.checked_add(count).ok_or_else(error)?;
            words = remaining;
        }
        Ok(value)
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "algebraic fixtures have valid dimensions"
)]
mod tests {
    use super::{InputEvaluation, SplitAddressWeights};
    use crate::points::{self, PointsError, WordLift};
    use jolt_field::{Zero, F128};

    fn boolean_cube_word(address: &[F128], bit_point: &[F128], index: usize, word: u64) -> F128 {
        let bits: F128 = (0..64)
            .filter(|bit| word >> bit & 1 != 0)
            .map(|bit| points::eq_index(bit_point, bit).unwrap())
            .sum();
        points::eq_index(address, index).unwrap() * bits
    }

    // keep: (e) contiguous segments reject words past the address domain
    #[test]
    fn contiguous_word_blocks_equal_the_boolean_cube_extension() {
        let address = std::array::from_fn::<_, 8, _>(|bit| F128::from_raw(13 + bit as u128));
        let bit_point = std::array::from_fn::<_, 6, _>(|bit| F128::from_raw(29 + bit as u128));
        for (start, count) in [(0, 0), (1, 1), (7, 65), (31, 97), (191, 65)] {
            let words: Vec<u64> = (0..count)
                .map(|offset| match offset % 3 {
                    0 => 0,
                    1 => u64::MAX,
                    _ => 0x8000_0001_0000_0080,
                })
                .collect();
            let expected: F128 = words
                .iter()
                .enumerate()
                .map(|(offset, &word)| {
                    boolean_cube_word(&address, &bit_point, start + offset, word)
                })
                .sum();
            let evaluation = SplitAddressWeights::new(&address).unwrap();
            let lift = WordLift::new(&bit_point).unwrap();
            assert_eq!(evaluation.segment(start, &words, &lift).unwrap(), expected);
        }
        let evaluation = SplitAddressWeights::new(&address).unwrap();
        let lift = WordLift::new(&bit_point).unwrap();
        assert_eq!(evaluation.segment(256, &[], &lift).unwrap(), F128::zero());
        assert!(evaluation.segment(256, &[0], &lift).is_err());
    }

    // keep: (e) sparse evaluation rejects the first out-of-domain word
    #[test]
    fn sparse_word_blocks_equal_the_boolean_cube_extension_in_slice_order() {
        let address = std::array::from_fn::<_, 8, _>(|bit| F128::from_raw(13 + bit as u128));
        let bit_point = std::array::from_fn::<_, 6, _>(|bit| F128::from_raw(29 + bit as u128));
        let evaluation = InputEvaluation {
            lift: WordLift::new(&bit_point).unwrap(),
            address: SplitAddressWeights::new(&address).unwrap(),
        };
        let words = [
            (15, 0x80),
            (16, 0x8000_0000_0000_0000),
            (31, 0),
            (16, 1),
            (255, u64::MAX),
            (15, 0x100),
        ];
        let expected: F128 = words
            .iter()
            .map(|&(index, word)| boolean_cube_word(&address, &bit_point, index as usize, word))
            .sum();
        assert_eq!(evaluation.evaluate(&words).unwrap(), expected);
        assert_eq!(evaluation.evaluate(&[]).unwrap(), F128::zero());
        assert_eq!(
            evaluation.evaluate(&[(15, 1), (300, 0), (256, 1)]),
            Err(PointsError::Index {
                index: 300,
                variables: address.len(),
            }),
        );
    }
}
