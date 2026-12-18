use super::{
    flag_bit, flag_value, key_word, linear_trials, record_flags, DIVISOR_SIGN_BIT, KEYS_DIFFER_BIT,
    ZERO_DIVISOR_BIT,
};
use crate::bitz::witness::source::{RecordReader, RECORD_TILE};
use binary_jolt_arith::integer::{Comparison, LessThan, MOpcode, Record};
use binary_jolt_kernels::fold::fold_adjacent;
use binary_jolt_kernels::round::bind_pair;
use binary_jolt_verifier::bitz::sparse::{ComparisonCoefficients, ComparisonFactors, SparseError};
use jolt_field::{One, Zero, F128};
use rayon::prelude::*;

type Nibbles = [[F128; 16]; 16];

struct Histogram {
    words: Vec<[Nibbles; 3]>,
    flags: [[F128; 8]; 64],
}

impl Histogram {
    fn new() -> Self {
        Self {
            words: vec![[[[F128::zero(); 16]; 16]; 3]; 64],
            flags: [[F128::zero(); 8]; 64],
        }
    }

    fn collect(
        opcode: MOpcode,
        source: &RecordReader<'_>,
        comparison: Comparison,
        equalities: &[F128],
    ) -> Result<Self, SparseError> {
        let tiles = source.live().div_ceil(RECORD_TILE);
        let tiles_per_job = tiles.div_ceil(rayon::current_num_threads()).max(1);
        Ok((0..tiles.div_ceil(tiles_per_job))
            .into_par_iter()
            .map(|job| {
                let mut sums = Self::new();
                let first = job * tiles_per_job;
                for tile in first..(first + tiles_per_job).min(tiles) {
                    let start = tile * RECORD_TILE;
                    let records = source
                        .tile(start, RECORD_TILE.min(source.live() - start))
                        .map_err(|_| SparseError::Shape)?;
                    for (index, record) in records.iter() {
                        sums.add(opcode, comparison, record, equalities[index])?;
                    }
                }
                Ok::<_, SparseError>(sums)
            })
            .try_reduce_with(|mut left, right| {
                for (left, right) in left.words.iter_mut().zip(right.words) {
                    for (left, right) in left
                        .iter_mut()
                        .flatten()
                        .flatten()
                        .zip(right.into_iter().flatten().flatten())
                    {
                        *left += right;
                    }
                }
                for (left, right) in left
                    .flags
                    .iter_mut()
                    .flatten()
                    .zip(right.flags.into_iter().flatten())
                {
                    *left += right;
                }
                Ok(left)
            })
            .transpose()?
            .unwrap_or_else(Self::new))
    }

    #[inline]
    fn add(
        &mut self,
        opcode: MOpcode,
        comparison: Comparison,
        record: Record,
        weight: F128,
    ) -> Result<(), SparseError> {
        let position = usize::from(record.position);
        let words = self.words.get_mut(position).ok_or(SparseError::Shape)?;
        let flags = record_flags(opcode, record);
        let different = usize::from(flag_bit(flags, KEYS_DIFFER_BIT));
        let left = key_word(opcode, record, comparison.left);
        let right = key_word(opcode, record, comparison.right);
        self.flags[position][usize::from(flags)] += weight;
        Self::add_word(&mut words[different], left ^ right, weight);
        if record.keys_differ {
            Self::add_word(&mut words[2], right, weight);
        }
        Ok(())
    }

    #[inline]
    fn add_word(buckets: &mut Nibbles, mut word: u64, weight: F128) {
        for nibble in buckets {
            if word == 0 {
                break;
            }
            nibble[(word & 15) as usize] += weight;
            word >>= 4;
        }
    }

    fn bits(nibbles: &Nibbles) -> [F128; 64] {
        let mut bits = [F128::zero(); 64];
        for (outputs, buckets) in bits.as_chunks_mut::<4>().0.iter_mut().zip(nibbles) {
            for (pattern, weight) in buckets.iter().copied().enumerate().skip(1) {
                let mut pattern = pattern;
                while pattern != 0 {
                    outputs[pattern.trailing_zeros() as usize] += weight;
                    pattern &= pattern - 1;
                }
            }
        }
        bits
    }
}

pub(super) struct BooleanAggregates {
    // Position-major; binding a bit folds adjacent rows without moving bins.
    differences: Vec<[F128; 2]>,
    right: Vec<[F128; 64]>,
    different: Box<[F128; 64]>,
    target: F128,
}

impl BooleanAggregates {
    pub(super) fn new(
        opcode: MOpcode,
        source: &RecordReader<'_>,
        comparison: Comparison,
        equalities: &[F128],
        capacity: usize,
    ) -> Result<Self, SparseError> {
        let mut histogram = Histogram::collect(opcode, source, comparison, equalities)?;
        if source.live() < capacity {
            let padding = F128::one() + histogram.flags.iter().flatten().copied().sum::<F128>();
            histogram.add(opcode, comparison, opcode.dummy(), padding)?;
        }
        let mut differences = Vec::with_capacity(64 * 64);
        let mut right = Vec::with_capacity(64);
        for [same, different, right_key] in &histogram.words {
            let same = Histogram::bits(same);
            let different = Histogram::bits(different);
            differences.extend(same.into_iter().zip(different).map(|(a, b)| [a, b]));
            right.push(Histogram::bits(right_key));
        }
        let different = histogram.flags.each_ref().map(|flags| {
            flags
                .iter()
                .copied()
                .enumerate()
                .filter(|(bits, _)| flag_bit(*bits as u8, KEYS_DIFFER_BIT) != 0)
                .map(|(_, weight)| weight)
                .sum()
        });
        let target = ComparisonCoefficients::from_factors(
            comparison.target,
            ComparisonFactors {
                indicators: [F128::zero(); 2],
                body: F128::zero(),
                output: F128::one(),
                position_zero: F128::one(),
            },
        );
        let target = histogram
            .flags
            .into_iter()
            .map(|flags| {
                flags
                    .into_iter()
                    .enumerate()
                    .map(|(bits, weight)| {
                        let bit = |index| flag_value(bits as u8, index);
                        let mut values = [F128::zero(); 8];
                        [values[5], values[6], values[7]] = [
                            bit(KEYS_DIFFER_BIT),
                            bit(ZERO_DIVISOR_BIT),
                            bit(DIVISOR_SIGN_BIT),
                        ];
                        target.evaluate_selected(weight, &values, F128::zero(), F128::one())
                    })
                    .sum::<F128>()
            })
            .sum();
        Ok(Self {
            differences,
            right,
            different: Box::new(different),
            target,
        })
    }

    pub(super) fn bind_bit(&mut self, point: F128) -> Result<(), SparseError> {
        fold_adjacent(&mut self.differences, |low, high| {
            std::array::from_fn(|i| bind_pair(low[i], high[i], point))
        })
        .map_err(|_| SparseError::Shape)
    }

    pub(super) fn difference_trials(
        &self,
        position: usize,
        width: usize,
    ) -> impl Iterator<Item = [[F128; 4]; 2]> + '_ {
        self.differences[position * width..][..width]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[low, high]| std::array::from_fn(|k| linear_trials([low[k], high[k]])))
    }

    pub(super) fn difference(&self, position: usize) -> [F128; 2] {
        self.differences[position]
    }

    pub(super) fn right_at(&self, position: usize) -> F128 {
        self.right[position][position]
    }

    pub(super) fn right_trials(&self, position: usize, prefix_weights: &[F128]) -> [F128; 3] {
        let width = prefix_weights.len();
        let start = position / (2 * width) * (2 * width);
        let pair = std::array::from_fn(|side| {
            self.right[position][start + side * width..][..width]
                .iter()
                .zip(prefix_weights)
                .map(|(&value, &weight)| value * weight)
                .sum()
        });
        linear_trials(pair)
    }

    pub(super) fn evaluate(
        &self,
        target: LessThan,
        mut factors: ComparisonFactors,
        position: usize,
        differences: [F128; 2],
        right_k: F128,
        position_mass: F128,
    ) -> F128 {
        let mut values = [F128::zero(); 8];
        values[0] = differences[0];
        let same = ComparisonCoefficients::from_factors(target, factors).evaluate_selected(
            F128::one(),
            &values,
            position_mass,
            F128::zero(),
        );
        // The K=1 cohort contributes one copy of the equal indicator per
        // weighted row. The other terms are already linear in their aggregates.
        factors.indicators[1] *= self.different[position];
        values[0] = differences[1];
        values[2] = right_k;
        values[5] = F128::one();
        same + ComparisonCoefficients::from_factors(target, factors).evaluate_selected(
            F128::one(),
            &values,
            position_mass,
            F128::zero(),
        )
    }

    pub(super) fn target(&self, output: F128, position_zero: F128) -> F128 {
        output * position_zero * self.target
    }
}
