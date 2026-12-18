use crate::bitz::witness::source::RecordReader;
use crate::stages::hosted::HostedProver;
use binary_jolt_arith::integer::{Comparison, Key, MOpcode, Record, RecordWord};
use binary_jolt_kernels::fold::{fold_adjacent as fold_factors, DenseFoldPlan};
use binary_jolt_kernels::round::{bind_pair, fold_adjacent, linear_at_nodes};
use binary_jolt_verifier::bitz::piop::Block;
use binary_jolt_verifier::bitz::plan::LOG_N_LIMIT;
use binary_jolt_verifier::bitz::sparse::{
    ComparisonCoefficients, ComparisonFactors, ComparisonRelation, EndpointValues, SparseError,
};
use binary_jolt_verifier::points::equality_table;
use jolt_field::{One, Zero, F128};
use jolt_poly::{BindingOrder, EqPolynomial, GruenSplitEqPolynomial, PointRef, UnivariatePoly};
use jolt_sumcheck::prover::ProveRounds;
use jolt_sumcheck::SumcheckError;

mod aggregate;
mod records;

use aggregate::BooleanAggregates;
use records::{Message, RecordTail};

const KEYS_DIFFER_BIT: u32 = 0;
const ZERO_DIVISOR_BIT: u32 = 1;
const DIVISOR_SIGN_BIT: u32 = 2;

#[inline]
pub(super) fn comparison_flags(opcode: MOpcode, record: Record) -> [bool; 3] {
    [
        record.keys_differ,
        record.zero_divisor,
        opcode.width().sign(record.rs2),
    ]
}

#[inline]
fn record_flags(opcode: MOpcode, record: Record) -> u8 {
    let [keys_differ, zero_divisor, divisor_sign] = comparison_flags(opcode, record);
    (u8::from(keys_differ) << KEYS_DIFFER_BIT)
        | (u8::from(zero_divisor) << ZERO_DIVISOR_BIT)
        | (u8::from(divisor_sign) << DIVISOR_SIGN_BIT)
}

#[inline]
fn flag_bit(flags: u8, bit: u32) -> u8 {
    (flags >> bit) & 1
}

#[inline]
fn flag_value(flags: u8, bit: u32) -> F128 {
    F128::from_raw(u128::from(flag_bit(flags, bit)))
}

/// Boolean record aggregation for the small-coordinate prefix, then scalar folding.
pub struct ComparisonKernel<'a> {
    opcode: MOpcode,
    log_capacity: usize,
    records: RecordReader<'a>,
    comparison: Comparison,
    public: Box<PublicFactors>,
    degrees: Vec<usize>,
    prefix: Vec<F128>,
    bound: usize,
    equality: GruenSplitEqPolynomial<F128>,
    tau: Vec<F128>,
}

fn source(record: Record, word: RecordWord) -> u64 {
    match word {
        RecordWord::Rs1 => record.rs1,
        RecordWord::Rs2 => record.rs2,
        RecordWord::Rd => record.rd,
        RecordWord::Advice => record.advice,
    }
}

pub(super) fn key_word(opcode: MOpcode, record: Record, key: Key) -> u64 {
    let word = match key {
        Key::Word(word) => source(record, word),
        Key::Complement { word, sign } => {
            source(record, word)
                ^ (0u64.wrapping_sub(u64::from(opcode.width().sign(source(record, sign)))))
        }
    };
    opcode.width().truncate(word)
}

#[inline]
pub(super) fn linear_trials<const S: usize>([low, high]: [F128; 2]) -> [F128; S] {
    let [two, three, four, five, ..] = linear_at_nodes([low, low + high]);
    let trials = [low, high, two, three, four, five];
    std::array::from_fn(|i| trials[i])
}

pub(super) fn scalar_round<const C: usize, const S: usize>(
    mut columns: [&mut Vec<F128>; C],
    bind: Option<F128>,
    evaluate: impl Fn(&mut [F128; S], [[F128; 2]; C]) + Sync,
) -> Result<[F128; S], SparseError> {
    let len = columns[0].len();
    let stride = len.min(4096);
    let minimum = if bind.is_some() { 4 } else { 2 };
    if !len.is_power_of_two() || len < minimum || columns.iter().any(|col| col.len() != len) {
        return Err(SparseError::Shape);
    }
    let fold = bind
        .map(|_| DenseFoldPlan::new(len, stride, stride, 1))
        .transpose()
        .map_err(|_| SparseError::Shape)?;
    let values = scalar_chunks(
        columns.each_mut().map(|column| column.as_mut_slice()),
        stride,
        bind,
        &evaluate,
    );
    if let Some(plan) = fold {
        for column in columns {
            plan.compact(column).map_err(|_| SparseError::Shape)?;
        }
    }
    Ok(values)
}

fn scalar_chunks<const C: usize, const S: usize>(
    mut columns: [&mut [F128]; C],
    stride: usize,
    bind: Option<F128>,
    evaluate: &(impl Fn(&mut [F128; S], [[F128; 2]; C]) + Sync),
) -> [F128; S] {
    let len = columns[0].len();
    if len > stride {
        let mut halves = columns.map(|column| column.split_at_mut(len / 2));
        let high = halves.each_mut().map(|(_, high)| std::mem::take(high));
        let low = halves.map(|(low, _)| low);
        let (low, high) = rayon::join(
            || scalar_chunks(low, stride, bind, evaluate),
            || scalar_chunks(high, stride, bind, evaluate),
        );
        return std::array::from_fn(|i| low[i] + high[i]);
    }
    let mut sums = [F128::zero(); S];
    if let Some(challenge) = bind {
        // A chunk writes two restricted rows only after it has read their four inputs.
        for (output, input) in (0..len / 2).step_by(2).zip((0..len).step_by(4)) {
            let pairs = columns.each_mut().map(|column| {
                let pair = [
                    bind_pair(column[input], column[input + 1], challenge),
                    bind_pair(column[input + 2], column[input + 3], challenge),
                ];
                column[output..output + 2].copy_from_slice(&pair);
                pair
            });
            evaluate(&mut sums, pairs);
        }
    } else {
        for input in (0..len).step_by(2) {
            evaluate(
                &mut sums,
                std::array::from_fn(|i| [columns[i][input], columns[i][input + 1]]),
            );
        }
    }
    sums
}

enum PublicFactors {
    Prefix(FactorCache, BooleanAggregates),
    Scalar(ComparisonCoefficients, Box<RecordTail>),
}

struct FactorCache {
    // Bit variables precede position variables; the next variable is adjacent.
    indicators: Vec<[F128; 2]>,
    body: Vec<F128>,
    output: Vec<F128>,
    position_zero: Vec<F128>,
}

impl FactorCache {
    fn new(relation: &ComparisonRelation) -> Result<Self, SparseError> {
        let vertices: [[F128; 6]; 64] = std::array::from_fn(|vertex| {
            std::array::from_fn(|bit| F128::from_raw(((vertex >> bit) & 1) as u128))
        });
        let mut cache = Self {
            indicators: Vec::with_capacity(64 * 64),
            body: Vec::with_capacity(64),
            output: Vec::with_capacity(64),
            position_zero: Vec::with_capacity(64),
        };
        for (position_index, position) in vertices.iter().enumerate() {
            for (bit_index, bit) in vertices.iter().enumerate() {
                let factors = relation.bind_bits(bit, position)?.factors();
                cache.indicators.push(factors.indicators);
                if position_index == 0 {
                    cache.body.push(factors.body);
                    cache.output.push(factors.output);
                }
                if bit_index == 0 {
                    cache.position_zero.push(factors.position_zero);
                }
            }
        }
        Ok(cache)
    }

    fn bind(&mut self, round: usize, challenge: F128) -> Result<(), SparseError> {
        fold_factors(&mut self.indicators, |low, high| {
            std::array::from_fn(|i| bind_pair(low[i], high[i], challenge))
        })
        .map_err(|_| SparseError::Shape)?;
        if round < 6 {
            fold_adjacent(&mut self.body, challenge).map_err(|_| SparseError::Shape)?;
            fold_adjacent(&mut self.output, challenge).map_err(|_| SparseError::Shape)
        } else {
            fold_adjacent(&mut self.position_zero, challenge).map_err(|_| SparseError::Shape)
        }
    }

    fn factors_at(&self, bit: usize, position: usize) -> ComparisonFactors {
        ComparisonFactors {
            indicators: self.indicators[position * self.body.len() + bit],
            body: self.body[bit],
            output: self.output[bit],
            position_zero: self.position_zero[position],
        }
    }

    fn indicator_trials<const S: usize>(&self) -> Vec<[[F128; 2]; S]> {
        self.indicators
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[low, high]| {
                let less = linear_trials::<S>([low[0], high[0]]);
                let equal = linear_trials::<S>([low[1], high[1]]);
                std::array::from_fn(|i| [less[i], equal[i]])
            })
            .collect()
    }

    fn bit_trials(&self) -> Vec<([F128; 4], [F128; 4])> {
        self.body
            .as_chunks::<2>()
            .0
            .iter()
            .zip(self.output.as_chunks::<2>().0)
            .map(|(&body, &output)| (linear_trials::<4>(body), linear_trials::<4>(output)))
            .collect()
    }
}

impl<'a> ComparisonKernel<'a> {
    #[cfg(test)]
    pub fn new(
        block: Block,
        records: &'a [Record],
        relation: ComparisonRelation,
        record_rounds: usize,
    ) -> Result<Self, SparseError> {
        let opcode = block.opcode().ok_or(SparseError::Shape)?;
        if record_rounds != block.log_capacity {
            return Err(SparseError::Shape);
        }
        let degrees = EndpointValues::comparison(Default::default(), relation.comparison.target)
            .degrees(opcode, block.log_capacity);
        Self::from_reader(
            block,
            RecordReader::supplied(opcode, records),
            relation,
            degrees,
        )
    }

    pub(crate) fn from_reader(
        block: Block,
        records: RecordReader<'a>,
        relation: ComparisonRelation,
        degrees: Vec<usize>,
    ) -> Result<Self, SparseError> {
        let opcode = block.opcode().ok_or(SparseError::Shape)?;
        if block.log_capacity > usize::from(LOG_N_LIMIT)
            || opcode.class().comparison() != Some(&relation.comparison)
            || relation.tau.len() != block.log_capacity
        {
            return Err(SparseError::Shape);
        }
        let capacity = 1usize
            .checked_shl(block.log_capacity as u32)
            .ok_or(SparseError::Shape)?;
        if block.records > capacity as u64 || records.live() as u64 != block.records {
            return Err(SparseError::Shape);
        }
        let sums = {
            let _span =
                tracing::info_span!("bitz.sparse.comparison.aggregate", opcode = ?opcode).entered();
            let weights = EqPolynomial::evals_prefix(
                &PointRef::low_to_high(&relation.tau),
                None,
                records.live(),
            );
            BooleanAggregates::new(opcode, &records, relation.comparison, &weights, capacity)?
        };
        let equality = GruenSplitEqPolynomial::new(
            &PointRef::low_to_high(&relation.tau),
            BindingOrder::LowToHigh,
        );
        let public = Box::new(PublicFactors::Prefix(FactorCache::new(&relation)?, sums));
        Ok(Self {
            opcode,
            log_capacity: block.log_capacity,
            records,
            comparison: relation.comparison,
            public,
            degrees,
            prefix: Vec::with_capacity(12),
            bound: 0,
            equality,
            tau: relation.tau,
        })
    }

    fn bit_evaluations(&self) -> Result<[F128; 4], SparseError> {
        let PublicFactors::Prefix(cache, aggregates) = self.public.as_ref() else {
            return Err(SparseError::Shape);
        };
        let bit_factors = cache.bit_trials();
        let indicators = cache.indicator_trials::<4>();
        let mut sums = std::array::from_fn(|trial| {
            bit_factors
                .iter()
                .map(|(_, output)| aggregates.target(output[trial], F128::one()))
                .sum()
        });
        for (position, indicators) in indicators.chunks_exact(bit_factors.len()).enumerate() {
            let right = aggregates.right_at(position);
            let differences = aggregates.difference_trials(position, cache.body.len());
            for ((indicators, (body, output)), differences) in
                indicators.iter().zip(&bit_factors).zip(differences)
            {
                for (trial, sum) in sums.iter_mut().enumerate() {
                    let factors = ComparisonFactors {
                        indicators: indicators[trial],
                        body: body[trial],
                        output: output[trial],
                        position_zero: F128::zero(),
                    };
                    *sum += aggregates.evaluate(
                        self.comparison.target,
                        factors,
                        position,
                        differences.map(|values| values[trial]),
                        right,
                        F128::one(),
                    );
                }
            }
        }
        Ok(sums)
    }

    fn position_evaluations(&self) -> Result<[F128; 3], SparseError> {
        let PublicFactors::Prefix(cache, aggregates) = self.public.as_ref() else {
            return Err(SparseError::Shape);
        };
        let prefix_weights = equality_table(&self.prefix[6..]).map_err(|_| SparseError::Shape)?;
        let indicators = cache.indicator_trials::<3>();
        let width = prefix_weights.len();
        let mut sums = [F128::zero(); 3];
        let zero_basis = linear_trials::<3>([cache.position_zero[0], cache.position_zero[1]]);
        for (trial, sum) in sums.iter_mut().enumerate() {
            *sum = aggregates.target(cache.output[0], zero_basis[trial]);
        }
        for position in 0..64 {
            let weight = prefix_weights[position % width];
            let mass = linear_trials::<3>(if position & width == 0 {
                [weight, F128::zero()]
            } else {
                [F128::zero(), weight]
            });
            let right = aggregates.right_trials(position, &prefix_weights);
            let differences = aggregates.difference(position);
            let indicators = indicators[position / (2 * width)];
            for (trial, sum) in sums.iter_mut().enumerate() {
                let factors = ComparisonFactors {
                    indicators: indicators[trial],
                    body: cache.body[0],
                    output: cache.output[0],
                    position_zero: F128::zero(),
                };
                *sum += aggregates.evaluate(
                    self.comparison.target,
                    factors,
                    position,
                    differences,
                    right[trial],
                    mass[trial],
                );
            }
        }
        Ok(sums)
    }

    fn bind(&mut self, round: usize, point: F128) -> Result<(), SparseError> {
        if round != self.bound || round >= self.num_rounds() {
            return Err(SparseError::Shape);
        }
        if round < 12 {
            let PublicFactors::Prefix(cache, aggregates) = self.public.as_mut() else {
                return Err(SparseError::Shape);
            };
            cache.bind(round, point)?;
            self.prefix.push(point);
            if round < 6 {
                aggregates.bind_bit(point)?;
            } else if round == 11 {
                *self.public = PublicFactors::Scalar(
                    ComparisonCoefficients::from_factors(
                        self.comparison.target,
                        cache.factors_at(0, 0),
                    ),
                    Box::new(RecordTail::new(
                        self.opcode,
                        self.log_capacity,
                        self.comparison,
                        &self.prefix[..6],
                        &self.prefix[6..],
                    )?),
                );
            }
        } else {
            let PublicFactors::Scalar(_, tail) = self.public.as_mut() else {
                return Err(SparseError::Shape);
            };
            tail.finish(point)?;
        }
        self.bound += 1;
        Ok(())
    }

    fn record_evaluations(
        &mut self,
        bind: Option<F128>,
    ) -> Result<UnivariatePoly<F128>, SparseError> {
        let PublicFactors::Scalar(public, tail) = self.public.as_mut() else {
            return Err(SparseError::Shape);
        };
        let equality = &mut self.equality;
        if let Some(point) = bind {
            equality.round_mut().ok_or(SparseError::Shape)?.bind(point);
        }
        let round = equality.round().ok_or(SparseError::Shape)?;
        let tables = equality
            .remaining_tables_after(0)
            .ok_or(SparseError::Shape)?;
        let _span = bind.map(|_| {
            tracing::info_span!("bitz.sparse.comparison.records", opcode = ?self.opcode).entered()
        });
        let (mut sums, active_pairs) =
            tail.run(&self.records, Message::new(public, tables), bind)?;
        let dummy = public.evaluate(F128::one(), &tail.dummy());
        if !dummy.is_zero() {
            let first_remaining = self.tau.len() - equality.remaining_rounds() + 1;
            let suffix = PointRef::low_to_high(&self.tau[first_remaining..]);
            let correction = dummy * EqPolynomial::suffix_sum(&suffix, active_pairs);
            for sum in &mut sums {
                *sum += correction;
            }
        }
        let samples: [_; 5] = std::array::from_fn(|i| (F128::from_raw(i as u128), sums[i]));
        let body = UnivariatePoly::interpolate(&samples);
        Ok(round.gruen_mul(body.coefficients()))
    }

    pub fn endpoints(&self) -> Result<[F128; 8], SparseError> {
        if self.bound != self.num_rounds() {
            return Err(SparseError::Shape);
        }
        let PublicFactors::Scalar(_, tail) = self.public.as_ref() else {
            return Err(SparseError::Shape);
        };
        tail.endpoints(&self.records)
    }
}

impl ProveRounds<F128> for ComparisonKernel<'_> {
    fn num_rounds(&self) -> usize {
        self.degrees.len()
    }
    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        _previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        if round != self.bound + usize::from(bind.is_some()) || round >= self.num_rounds() {
            return Err(SumcheckError::backend(SparseError::Shape));
        }
        let bind = if self.bound < 12 {
            if let Some(point) = bind {
                self.bind(round - 1, point)
                    .map_err(SumcheckError::backend)?;
            }
            None
        } else {
            bind
        };
        let values = if round < 6 {
            tracing::info_span!("bitz.sparse.comparison.small_round", round)
                .in_scope(|| self.bit_evaluations().map(|values| values.to_vec()))
        } else if round < 12 {
            tracing::info_span!("bitz.sparse.comparison.small_round", round)
                .in_scope(|| self.position_evaluations().map(|values| values.to_vec()))
        } else {
            let message = self
                .record_evaluations(bind)
                .map_err(SumcheckError::backend)?;
            self.bound += usize::from(bind.is_some());
            return Ok(message);
        }
        .map_err(SumcheckError::backend)?;
        let samples: Vec<_> = values
            .into_iter()
            .enumerate()
            .map(|(i, value)| (F128::from_raw(i as u128), value))
            .collect();
        Ok(UnivariatePoly::interpolate(&samples))
    }
    fn finish_rounds(&mut self, point: F128) -> Result<(), SumcheckError<F128>> {
        self.bind(self.num_rounds() - 1, point)
            .map_err(SumcheckError::backend)?;
        Ok(())
    }
}

impl HostedProver for ComparisonKernel<'_> {
    fn absorbs_input(&self) -> bool {
        false
    }

    fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    fn input_claim(&self) -> F128 {
        F128::zero()
    }

    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        let values = self.endpoints().map_err(SumcheckError::backend)?;
        Ok(EndpointValues::comparison(values, self.comparison.target)
            .values()
            .to_vec())
    }
}

#[cfg(test)]
mod round_tests;

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "valid finite catalogue inputs and independent scalar restriction checks"
)]
mod tests {
    use super::{scalar_round, FactorCache};
    use binary_jolt_arith::integer::MOpcode;
    use binary_jolt_verifier::bitz::sparse::ComparisonRelation;
    use binary_jolt_verifier::points::equality_table;
    use jolt_field::{Zero, F128};

    #[test]
    fn fused_scalar_bind_preserves_order_across_fold_chunks() {
        let source: [Vec<F128>; 2] = std::array::from_fn(|column| {
            (0..8192)
                .map(|index| F128::from_raw((index + 1) as u128 * (77 + column as u128)))
                .collect()
        });
        let challenge = F128::from_raw((1 << 106) | 0x13);
        let weights = equality_table(&[challenge]).unwrap();
        let expected = source.each_ref().map(|column| {
            column
                .as_chunks::<2>()
                .0
                .iter()
                .map(|row| {
                    row.iter()
                        .zip(&weights)
                        .map(|(&value, &weight)| value * weight)
                        .sum::<F128>()
                })
                .collect::<Vec<_>>()
        });
        let mut columns = source;
        let [constant, at_one] =
            scalar_round(columns.each_mut(), Some(challenge), |sums, pairs| {
                sums[0] += pairs[0][0] * pairs[1][0];
                sums[1] += pairs[0][1] * pairs[1][1];
            })
            .unwrap();
        assert_eq!(columns, expected);
        for (node, actual) in [constant, at_one].into_iter().enumerate() {
            let sum = (node..expected[0].len())
                .step_by(2)
                .map(|slot| expected[0][slot] * expected[1][slot])
                .sum::<F128>();
            assert_eq!(actual, sum);
        }
    }

    #[test]
    fn cached_factors_match_the_relation_on_non_boolean_prefixes() {
        for opcode in [MOpcode::DIV, MOpcode::DIVU] {
            let relation = ComparisonRelation {
                comparison: *opcode.class().comparison().unwrap(),
                tau: vec![],
                xi: std::array::from_fn(|i| F128::from_raw(0x2f | ((i as u128 + 1) << 83))),
                alpha: F128::from_raw(0x71),
                beta: F128::from_raw(0x99),
            };
            let mut cache = FactorCache::new(&relation).unwrap();
            let mut point = [F128::zero(); 12];
            for round in 0..12 {
                let challenge = F128::from_raw(3 + round as u128 * 19 + (1 << 79));
                point[round] = challenge;
                cache.bind(round, challenge).unwrap();
                let bit_depth = (round + 1).min(6);
                let position_depth = (round + 1).saturating_sub(6);
                for bit in 0..1usize << (6 - bit_depth) {
                    for position in 0..1usize << (6 - position_depth) {
                        let mut trial = point;
                        for (i, value) in trial[bit_depth..6].iter_mut().enumerate() {
                            *value = F128::from_raw(((bit >> i) & 1) as u128);
                        }
                        for (i, value) in trial[6 + position_depth..].iter_mut().enumerate() {
                            *value = F128::from_raw(((position >> i) & 1) as u128);
                        }
                        assert_eq!(
                            cache.factors_at(bit, position),
                            relation
                                .bind_bits(&trial[..6], &trial[6..])
                                .unwrap()
                                .factors(),
                        );
                    }
                }
            }
        }
    }
}
