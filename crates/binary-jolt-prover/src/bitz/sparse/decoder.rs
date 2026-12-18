//! Packed-advice replay, bounded public position tables, then scalar folds.

use crate::bitz::witness::source::{DecoderRecord, RecordReader, RECORD_TILE};
use crate::stages::hosted::HostedProver;

#[cfg(test)]
use binary_jolt_arith::integer::Record;
use binary_jolt_arith::BitLinearMap;
use binary_jolt_kernels::packed::lift::PackedLinearMap;
use binary_jolt_kernels::round::fold_adjacent;
use binary_jolt_verifier::bitz::piop::Block;
use binary_jolt_verifier::bitz::plan::LOG_N_LIMIT;
#[cfg(test)]
use binary_jolt_verifier::bitz::sparse::EndpointValues;
use binary_jolt_verifier::bitz::sparse::{
    DecoderBitWeights, DecoderPositionWeights, DecoderWeights, SparseError,
};
use binary_jolt_verifier::points::equality_table;
use jolt_field::{One, Zero, F128};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::prover::ProveRounds;
use jolt_sumcheck::SumcheckError;
use rayon::prelude::*;

use super::comparison::{linear_trials, scalar_round};

enum Phase {
    Bits {
        point: Vec<F128>,
        weights: DecoderBitWeights,
    },
    Positions {
        words: Vec<F128>,
        point: Vec<F128>,
        weights: DecoderPositionWeights,
    },
    Records {
        tables: [Vec<F128>; 4],
    },
}

/// The decoder stores advice as packed words during bit rounds, folds only
/// public compact tables during position rounds.
pub struct DecoderKernel<'a> {
    records: RecordReader<'a>,
    block: Block,
    word_bits: usize,
    bit_rounds: usize,
    degrees: Vec<usize>,
    input_claim: F128,
    bound: usize,
    phase: Phase,
}

impl<'a> DecoderKernel<'a> {
    #[cfg(test)]
    pub fn new(
        block: Block,
        records: &'a [Record],
        weights: &DecoderWeights,
        record_rounds: usize,
        bit_rounds: usize,
    ) -> Result<Self, SparseError> {
        let opcode = block.opcode().ok_or(SparseError::Shape)?;
        if record_rounds != block.log_capacity || bit_rounds != weights.word_bits().ilog2() as usize
        {
            return Err(SparseError::Shape);
        }
        let degrees =
            EndpointValues::Decoder(Default::default()).degrees(opcode, block.log_capacity);
        Self::from_reader(
            block,
            RecordReader::supplied(opcode, records),
            weights,
            degrees,
            F128::zero(),
        )
    }

    pub(crate) fn from_reader(
        block: Block,
        records: RecordReader<'a>,
        weights: &DecoderWeights,
        degrees: Vec<usize>,
        input_claim: F128,
    ) -> Result<Self, SparseError> {
        let bit_rounds = weights.word_bits().ilog2() as usize;
        if block.log_capacity > usize::from(LOG_N_LIMIT)
            || block.log_capacity != weights.log_records()
            || u64::try_from(records.live()).ok() != Some(block.records)
            || !records.valid_positions().map_err(|_| SparseError::Shape)?
        {
            return Err(SparseError::Shape);
        }
        let capacity = 1usize << block.log_capacity;
        if records.live() > capacity {
            return Err(SparseError::Shape);
        }
        let bit_weights = weights.bit_rows()?;
        Ok(Self {
            records,
            block,
            word_bits: weights.word_bits(),
            bit_rounds,
            degrees,
            input_claim,
            bound: 0,
            phase: Phase::Bits {
                point: Vec::with_capacity(bit_rounds),
                weights: bit_weights,
            },
        })
    }

    #[cfg(test)]
    pub fn degree(&self, round: usize) -> usize {
        self.degrees[round]
    }

    /// Wbar and the two position digit views at the member's suffix point.
    pub fn endpoints(&self) -> Result<[F128; 3], SparseError> {
        if self.bound != self.num_rounds() {
            return Err(SparseError::Shape);
        }
        match &self.phase {
            Phase::Records { tables } => {
                let singleton =
                    |index: usize| match tables.get(index).ok_or(SparseError::Shape)?.as_slice() {
                        [value] => Ok(*value),
                        _ => Err(SparseError::Shape),
                    };
                Ok([singleton(1)?, singleton(2)?, singleton(3)?])
            }
            Phase::Bits { .. } | Phase::Positions { .. } => Err(SparseError::Shape),
        }
    }

    fn bind(&mut self, challenge: F128) -> Result<(), SparseError> {
        match &mut self.phase {
            Phase::Bits { point, weights } => {
                point.push(challenge);
                if point.len() == self.bit_rounds {
                    let bit_weights = equality_table(point).map_err(|_| SparseError::Shape)?;
                    let mut lift_weights = [F128::zero(); 64];
                    lift_weights[..bit_weights.len()].copy_from_slice(&bit_weights);
                    let lift = BitLinearMap::new(&lift_weights);
                    let mask = u64::MAX >> (64 - self.word_bits);
                    let capacity = 1usize << self.block.log_capacity;
                    let mut lifted = vec![F128::zero(); capacity];
                    lifted
                        .par_chunks_mut(RECORD_TILE)
                        .enumerate()
                        .try_for_each(|(chunk, lifted)| {
                            let start = chunk * RECORD_TILE;
                            let mut advice = [0; RECORD_TILE];
                            let advice = &mut advice[..lifted.len()];
                            self.records
                                .advice(start, advice)
                                .map_err(|_| SparseError::Shape)?;
                            for (slot, (lifted, &word)) in
                                (start..).zip(lifted.iter_mut().zip(advice.iter()))
                            {
                                *lifted = lift.evaluate(if slot < self.records.live() {
                                    word & mask
                                } else {
                                    0
                                });
                            }
                            Ok::<_, SparseError>(())
                        })?;
                    self.phase = Phase::Positions {
                        words: lifted,
                        point: Vec::with_capacity(6),
                        weights: weights.position_rows(point)?,
                    };
                }
            }
            Phase::Positions {
                words,
                point,
                weights,
            } => {
                point.push(challenge);
                weights.bind(challenge)?;
                if point.len() == 6 {
                    let capacity = 1usize << self.block.log_capacity;
                    let mut low = vec![F128::zero(); capacity];
                    let mut high = vec![F128::zero(); capacity];
                    let low_basis = equality_table(&point[..3]).map_err(|_| SparseError::Shape)?;
                    let high_basis = equality_table(&point[3..]).map_err(|_| SparseError::Shape)?;
                    let prepare =
                        |chunk: usize, public: &mut [F128], low: &mut [F128], high: &mut [F128]| {
                            let start = chunk * RECORD_TILE;
                            let mut positions = [0; RECORD_TILE];
                            let positions = &mut positions[..low.len()];
                            self.records
                                .positions(start, positions)
                                .map_err(|_| SparseError::Shape)?;
                            public.copy_from_slice(&weights.values_at_tile(start, public.len())?);
                            for (record, ((&supplied, low), high)) in
                                (start..).zip(positions.iter().zip(low).zip(high))
                            {
                                let position = if record < self.records.live() {
                                    supplied
                                } else {
                                    0
                                };
                                *low = low_basis[usize::from(position & 7)];
                                *high = high_basis[usize::from(position >> 3)];
                            }
                            Ok::<_, SparseError>(())
                        };
                    let mut public = vec![F128::zero(); capacity];
                    (
                        public.par_chunks_mut(RECORD_TILE),
                        low.par_chunks_mut(RECORD_TILE),
                        high.par_chunks_mut(RECORD_TILE),
                    )
                        .into_par_iter()
                        .enumerate()
                        .try_for_each(|(chunk, (public, low, high))| {
                            prepare(chunk, public, low, high)
                        })?;
                    let tables = [public, std::mem::take(words), low, high];
                    self.phase = Phase::Records { tables };
                }
            }
            Phase::Records { tables } => {
                for table in tables {
                    fold_adjacent(table, challenge).map_err(|_| SparseError::Shape)?;
                }
            }
        }
        self.bound += 1;
        Ok(())
    }

    fn bit_evaluations(&self) -> Result<Vec<(F128, F128)>, SparseError> {
        let Phase::Bits { point, weights } = &self.phase else {
            return Err(SparseError::Shape);
        };
        let prefix = equality_table(point).map_err(|_| SparseError::Shape)?;
        let lift = PackedLinearMap::new(&prefix, 4).map_err(|_| SparseError::Shape)?;
        let remaining = 1usize << (self.bit_rounds - point.len() - 1);
        let capacity = 1usize << self.block.log_capacity;
        let mask = u64::MAX >> (64 - self.word_bits);
        let low_mask = (1u64 << prefix.len()) - 1;
        let values = (0..capacity.div_ceil(RECORD_TILE))
            .into_par_iter()
            .map(|chunk| {
                let start = chunk * RECORD_TILE;
                let len = RECORD_TILE.min(capacity - start);
                let mut records = [DecoderRecord::default(); RECORD_TILE];
                let records = &mut records[..len];
                self.records
                    .decoder_tile(start, records)
                    .map_err(|_| SparseError::Shape)?;
                let mut positions = [None; RECORD_TILE];
                let mut active = false;
                for (slot, (record, position)) in records.iter_mut().zip(&mut positions).enumerate()
                {
                    record.advice = if start + slot < self.records.live() {
                        record.advice & mask
                    } else {
                        0
                    };
                    if record.advice != 0 {
                        *position = Some(record.position);
                        active = true;
                    }
                }
                let mut totals = [F128::zero(); 3];
                if !active {
                    return Ok(totals);
                }
                let public = weights.columns_at_tile(&prefix, start, &positions[..len])?;
                for ((record, position), column) in records
                    .iter()
                    .zip(&positions)
                    .zip(public.chunks_exact(64 / prefix.len()))
                {
                    if position.is_none() {
                        continue;
                    }
                    for suffix in 0..remaining {
                        let shift = 2 * suffix * prefix.len();
                        let words = linear_trials::<3>([
                            lift.evaluate((record.advice >> shift) & low_mask),
                            lift.evaluate((record.advice >> (shift + prefix.len())) & low_mask),
                        ]);
                        let public =
                            linear_trials::<3>([column[2 * suffix], column[2 * suffix + 1]]);
                        for ((total, word), public) in totals.iter_mut().zip(words).zip(public) {
                            *total += word * public;
                        }
                    }
                }
                Ok::<_, SparseError>(totals)
            })
            .try_reduce(
                || [F128::zero(); 3],
                |left, right| Ok(std::array::from_fn(|i| left[i] + right[i])),
            )?;
        Ok(values
            .into_iter()
            .enumerate()
            .map(|(x, value)| (F128::from_raw(x as u128), value))
            .collect())
    }

    fn position_evaluations(&self) -> Result<Vec<(F128, F128)>, SparseError> {
        let Phase::Positions {
            words,
            point,
            weights,
        } = &self.phase
        else {
            return Err(SparseError::Shape);
        };
        let prefix = equality_table(point).map_err(|_| SparseError::Shape)?;
        let mut position_basis = [[F128::zero(); 3]; 64];
        for (position, trials) in position_basis.iter_mut().enumerate() {
            let prefix = prefix
                .get(position & ((1usize << point.len()) - 1))
                .copied()
                .ok_or(SparseError::Shape)?;
            for (trial, coefficient) in trials.iter_mut().enumerate() {
                let x = F128::from_raw(trial as u128);
                let position_factor = if position >> point.len() & 1 == 1 {
                    x
                } else {
                    F128::one() + x
                };
                *coefficient = prefix * position_factor;
            }
        }
        let values = words
            .par_chunks(RECORD_TILE)
            .enumerate()
            .map(|(chunk, words)| {
                let mut totals = [F128::zero(); 3];
                if words.iter().all(Zero::is_zero) {
                    return Ok(totals);
                }
                let start = chunk * RECORD_TILE;
                let mut positions = [0; RECORD_TILE];
                let positions = &mut positions[..words.len()];
                self.records
                    .positions(start, positions)
                    .map_err(|_| SparseError::Shape)?;
                let selected: Vec<_> = positions
                    .iter()
                    .zip(words)
                    .enumerate()
                    .map(|(slot, (&supplied, word))| {
                        (!word.is_zero()).then_some(if start + slot < self.records.live() {
                            supplied
                        } else {
                            0
                        })
                    })
                    .collect();
                let public = weights.pairs_at_tile(start, &selected)?;
                for ((&position, &word), pair) in selected.iter().zip(words).zip(public) {
                    let Some(position) = position else { continue };
                    let basis = position_basis
                        .get(usize::from(position))
                        .ok_or(SparseError::Shape)?;
                    for ((total, &basis), public) in
                        totals.iter_mut().zip(basis).zip(linear_trials::<3>(pair))
                    {
                        *total += word * basis * public;
                    }
                }
                Ok::<_, SparseError>(totals)
            })
            .try_reduce(
                || [F128::zero(); 3],
                |left, right| Ok(std::array::from_fn(|i| left[i] + right[i])),
            )?;
        Ok(values
            .into_iter()
            .enumerate()
            .map(|(x, value)| (F128::from_raw(x as u128), value))
            .collect())
    }

    fn record_evaluations(&mut self, bind: Option<F128>) -> Result<Vec<(F128, F128)>, SparseError> {
        let accumulate = |sums: &mut [F128; 5], pairs: [[F128; 2]; 4]| {
            let trials = pairs.map(linear_trials::<5>);
            for (trial, sum) in sums.iter_mut().enumerate() {
                *sum += trials[0][trial] * trials[1][trial] * trials[2][trial] * trials[3][trial];
            }
        };
        let values = match &mut self.phase {
            Phase::Records { tables } => scalar_round(tables.each_mut(), bind, accumulate)?,
            Phase::Bits { .. } | Phase::Positions { .. } => return Err(SparseError::Shape),
        };
        Ok(values
            .into_iter()
            .enumerate()
            .map(|(x, value)| (F128::from_raw(x as u128), value))
            .collect())
    }
}

impl ProveRounds<F128> for DecoderKernel<'_> {
    fn num_rounds(&self) -> usize {
        self.degrees.len()
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        _previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        if let Some(challenge) = bind {
            if matches!(self.phase, Phase::Records { .. })
                && self.bound >= self.bit_rounds + 6
                && round == self.bound + 1
                && round < self.num_rounds()
            {
                let values = self
                    .record_evaluations(Some(challenge))
                    .map_err(SumcheckError::backend)?;
                self.bound += 1;
                return Ok(UnivariatePoly::interpolate(&values));
            }
            self.bind(challenge).map_err(SumcheckError::backend)?;
        }
        if round != self.bound || round >= self.num_rounds() {
            return Err(SumcheckError::backend(SparseError::Shape));
        }
        let values = match &self.phase {
            Phase::Bits { .. } => self.bit_evaluations(),
            Phase::Positions { .. } => self.position_evaluations(),
            Phase::Records { .. } => self.record_evaluations(None),
        }
        .map_err(SumcheckError::backend)?;
        Ok(UnivariatePoly::interpolate(&values))
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.bind(bind).map_err(SumcheckError::backend)
    }
}

impl HostedProver for DecoderKernel<'_> {
    fn absorbs_input(&self) -> bool {
        false
    }

    fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    fn input_claim(&self) -> F128 {
        self.input_claim
    }

    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        Ok(self.endpoints().map_err(SumcheckError::backend)?.to_vec())
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "fixture construction and proving must succeed"
    )]

    use super::{DecoderKernel, DecoderWeights, RECORD_TILE};
    use binary_jolt_arith::integer::MOpcode;
    use binary_jolt_verifier::bitz::bridge::weights::{Omega, OmegaTensor};
    use binary_jolt_verifier::bitz::piop::{Block, ClassKind};
    use jolt_field::{Zero, F128};
    use jolt_sumcheck::prover::ProveRounds;

    #[test]
    fn inactive_decoder_tile_has_zero_round_totals() {
        let opcode = MOpcode::REMW;
        let record = opcode.encode(0, 1);
        assert_eq!(record.advice, 0);
        let records = [record; RECORD_TILE];
        let log_capacity = RECORD_TILE.ilog2() as usize;
        let block = Block {
            kind: ClassKind::M(opcode),
            records: RECORD_TILE as u64,
            log_capacity,
            offset: 0,
        };
        let challenge = F128::from_raw(5);
        let scalar = OmegaTensor::scalar_window(0, vec![challenge; log_capacity]).unwrap();
        let omega = Omega::tensors(vec![scalar]).unwrap();
        let weights = DecoderWeights::new(omega.clone(), omega, 32, log_capacity).unwrap();
        let mut kernel = DecoderKernel::new(block, &records, &weights, log_capacity, 5).unwrap();

        for round in 0..kernel.num_rounds() {
            let bind = (round != 0).then_some(challenge);
            let message = kernel.prove_round(bind, round, F128::zero()).unwrap();
            assert!(message.is_zero(), "round {round}");
        }
    }
}
