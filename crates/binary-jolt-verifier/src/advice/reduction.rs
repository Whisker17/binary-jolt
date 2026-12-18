//! Masked initial-RAM reduction for one committed advice region.

use super::{AdviceError, AdviceRegion};
use crate::bitz::proof::wire::{write_nonce, write_values, Reader, WireBound};
use crate::error::{BinaryJoltVerifierError, ProofDecodeError};
use crate::points::{eq_index, PointsError};
use crate::proof::stream::ProofChannel;
use crate::public::image_init::word_weights;
use crate::stages::reduce::cycles::columns::{ColumnsClaim, PARTIALS};
use binary_jolt_arith::{LOG_ROW_WORDS, LOG_SHEET_COLUMNS, SHEET_COLUMNS};
use binary_jolt_transcript::sumcheck::BinaryDegreeSchedule;
use jolt_field::{One, Zero, F128};
use jolt_sumcheck::{
    round_pow_bits, verify_single, DegreeSchedule, SingleFormat, SingleInstance,
    SingleSumcheckProof, SumcheckError,
};
use jolt_transcript::{FieldTranscript, VerificationError};
use thiserror::Error;

pub const DEGREE: usize = 2;

#[derive(Debug, Error)]
pub enum AdviceReductionError {
    #[error("the advice reduction geometry or terminal claim is inconsistent")]
    Claim,
    #[error(transparent)]
    Points(#[from] PointsError),
    #[error(transparent)]
    Sumcheck(#[from] SumcheckError<F128>),
    #[error(transparent)]
    Decode(#[from] ProofDecodeError),
    #[error(transparent)]
    Transcript(#[from] VerificationError),
}

/// The scalar precedes the rounds. All 256 raw columns precede compression.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdviceReductionProof {
    pub evaluation: F128,
    pub rounds: SingleSumcheckProof<F128>,
    pub columns: [F128; SHEET_COLUMNS],
}

pub(crate) fn wire_bound<T: FieldTranscript<F128>>(
    region: &AdviceRegion,
) -> Result<u64, AdviceReductionError> {
    let rounds = usize::from(region.log_words());
    let mut bound = WireBound::default();
    bound.fields(1 + SHEET_COLUMNS + DEGREE * rounds)?;
    bound.nonces(round_pow_bits::<F128, T>(DEGREE)?, rounds)?;
    Ok(bound.bytes())
}

impl AdviceReductionProof {
    pub(crate) fn first_pass<T: FieldTranscript<F128>>(
        bytes: &[u8],
        region: &AdviceRegion,
    ) -> Result<(), AdviceReductionError> {
        let variables = usize::from(region.log_words());
        let mut reader = Reader::new(bytes);
        let _ = reader.take(16)?;
        let bits = round_pow_bits::<F128, T>(DEGREE)?;
        for _ in 0..variables {
            let _ = reader.take(16 * DEGREE)?;
            let _ = reader.nonce(bits)?;
        }
        let _ = reader.take(16 * SHEET_COLUMNS)?;
        reader.finish()?;
        Ok(())
    }

    pub fn read<T: FieldTranscript<F128>>(
        bytes: &[u8],
        region: &AdviceRegion,
    ) -> Result<Self, AdviceReductionError> {
        Self::first_pass::<T>(bytes, region)?;
        let variables = usize::from(region.log_words());
        let mut reader = Reader::new(bytes);
        let evaluation = reader
            .values(1)?
            .first()
            .copied()
            .ok_or(AdviceReductionError::Claim)?;
        let bits = round_pow_bits::<F128, T>(DEGREE)?;
        let mut rounds = Vec::with_capacity(variables);
        let mut pow_nonces = Vec::new();
        for _ in 0..variables {
            rounds.push(reader.values(DEGREE)?);
            pow_nonces.extend(reader.nonce(bits)?);
        }
        let columns = reader
            .values(SHEET_COLUMNS)?
            .try_into()
            .map_err(|_| AdviceReductionError::Claim)?;
        reader.finish()?;
        Ok(Self {
            evaluation,
            rounds: SingleSumcheckProof { rounds, pow_nonces },
            columns,
        })
    }

    pub fn write<T: FieldTranscript<F128>>(
        &self,
        region: &AdviceRegion,
    ) -> Result<Vec<u8>, AdviceReductionError> {
        let variables = usize::from(region.log_words());
        let bits = round_pow_bits::<F128, T>(DEGREE)?;
        let nonce_count = if bits == 0 { 0 } else { variables };
        if self.rounds.rounds.len() != variables
            || self.rounds.rounds.iter().any(|round| round.len() != DEGREE)
            || self.rounds.pow_nonces.len() != nonce_count
        {
            return Err(AdviceReductionError::Claim);
        }
        let mut bytes = Vec::new();
        write_values(&mut bytes, &[self.evaluation]);
        let mut nonces = self.rounds.pow_nonces.iter().copied();
        for round in &self.rounds.rounds {
            write_values(&mut bytes, round);
            write_nonce(
                &mut bytes,
                bits,
                if bits == 0 { None } else { nonces.next() },
            )?;
        }
        write_values(&mut bytes, &self.columns);
        Ok(bytes)
    }
}

pub fn instance(region: &AdviceRegion, evaluation: F128) -> SingleInstance<F128> {
    SingleInstance {
        input_claim: evaluation,
        rounds: usize::from(region.log_words()),
        degree: DEGREE,
        format: SingleFormat::Compressed,
    }
}

pub fn validate_points(
    region: &AdviceRegion,
    address: &[F128],
    bit: &[F128],
) -> Result<(), AdviceReductionError> {
    let variables = usize::from(region.log_words());
    if bit.len() != 6
        || variables < LOG_ROW_WORDS
        || variables != region.geometry().log_rows + LOG_ROW_WORDS
        || address.len() > 61
        || address.len() < variables
        || region.capacity_bytes() < 8
        || !region.capacity_bytes().is_power_of_two()
        || region.byte_length() == 0
        || region.byte_length() > region.capacity_bytes()
    {
        return Err(AdviceReductionError::Claim);
    }
    Ok(())
}

/// Number of local coordinates shared by the capacity and the packed source.
pub fn aligned_variables(region: &AdviceRegion) -> usize {
    usize::from(region.log_words()).min((region.capacity_bytes() / 8).trailing_zeros() as usize)
}

/// `sum_{j<q} eq(u,j) eq(address,start+j)`, including the tiny-capacity padding.
pub fn full_weight(
    region: &AdviceRegion,
    address: &[F128],
    point: &[F128],
) -> Result<F128, AdviceReductionError> {
    let variables = usize::from(region.log_words());
    if point.len() != variables {
        return Err(AdviceReductionError::Claim);
    }
    let d = aligned_variables(region);
    let (a_low, a_high) = address
        .split_at_checked(d)
        .ok_or(AdviceReductionError::Claim)?;
    let (u_low, u_high) = point
        .split_at_checked(d)
        .ok_or(AdviceReductionError::Claim)?;
    let prefix = region.byte_length() / 8;
    let domain = 1_u64
        .checked_shl(d as u32)
        .ok_or(AdviceReductionError::Claim)?;
    if prefix > domain || region.start_word() & (domain - 1) != 0 {
        return Err(AdviceReductionError::Claim);
    }
    let less = weighted_prefix(a_low, u_low, prefix, domain);
    let high = eq_index(a_high, (region.start_word() >> d) as usize)?;
    let padding = u_high.iter().map(|&u| F128::one() + u).product::<F128>();
    Ok(high * padding * less)
}

fn weighted_prefix(address: &[F128], point: &[F128], prefix: u64, domain: u64) -> F128 {
    if prefix == domain {
        return point
            .iter()
            .zip(address)
            .map(|(&u, &a)| (F128::one() + u) * (F128::one() + a) + u * a)
            .product();
    }
    let mut equal = F128::one();
    let mut less = F128::zero();
    for (position, (&u, &a)) in point.iter().zip(address).enumerate().rev() {
        let zero = (F128::one() + u) * (F128::one() + a);
        let one = u * a;
        let is_one = prefix >> position & 1 == 1;
        less = less * (zero + one) + if is_one { equal * zero } else { F128::zero() };
        equal *= if is_one { one } else { zero };
    }
    less
}

/// Checks the masked terminal formula, binds its columns, then compresses the PCS claim.
pub fn finish<T: FieldTranscript<F128>>(
    region: &AdviceRegion,
    address: &[F128],
    bit: &[F128],
    point: &[F128],
    terminal: F128,
    columns: &[F128; SHEET_COLUMNS],
    transcript: &mut T,
) -> Result<ColumnsClaim, AdviceReductionError> {
    validate_points(region, address, bit)?;
    let low = point
        .get(..LOG_ROW_WORDS)
        .ok_or(AdviceReductionError::Claim)?;
    let row = point
        .get(LOG_ROW_WORDS..)
        .ok_or(AdviceReductionError::Claim)?;
    let weights = word_weights(low, bit)?;
    let all = weights
        .iter()
        .zip(columns)
        .map(|(&w, &c)| w * c)
        .sum::<F128>();
    let partial_bits = (region.byte_length() % 8 * 8) as usize;
    let mut expected = full_weight(region, address, point)? * all;
    if partial_bits != 0 {
        let index =
            usize::try_from(region.byte_length() / 8).map_err(|_| AdviceReductionError::Claim)?;
        let global = region
            .start_word()
            .checked_add(index as u64)
            .ok_or(AdviceReductionError::Claim)?;
        let partial = weights
            .iter()
            .zip(columns)
            .enumerate()
            .filter(|(lane, _)| lane % 64 < partial_bits)
            .map(|(_, (&w, &c))| w * c)
            .sum::<F128>();
        expected += eq_index(point, index)? * eq_index(address, global as usize)? * partial;
    }
    if terminal != expected {
        return Err(AdviceReductionError::Claim);
    }
    for column in columns {
        transcript.append(column);
    }
    let column_point: Vec<F128> = transcript.challenge_vector(LOG_SHEET_COLUMNS)?;
    let high = column_point
        .last()
        .copied()
        .ok_or(AdviceReductionError::Claim)?;
    let (low_columns, high_columns) = columns.split_at(PARTIALS);
    let mut partials = [F128::zero(); PARTIALS];
    for ((partial, &low), &upper) in partials.iter_mut().zip(low_columns).zip(high_columns) {
        *partial = low + high * (low + upper);
    }
    Ok(ColumnsClaim::new(column_point, row.to_vec(), partials))
}

/// Genesis supplies the single-instance input before the first compressed round.
pub fn verify_stream<T: FieldTranscript<F128>>(
    region: &AdviceRegion,
    address: &[F128],
    bit: &[F128],
    channel: &mut ProofChannel<'_, T>,
) -> Result<(F128, ColumnsClaim), BinaryJoltVerifierError> {
    validate_points(region, address, bit).map_err(AdviceError::from)?;
    let [evaluation] = channel.stream.values()?;
    channel.transcript.append(&evaluation);
    let schedule = DegreeSchedule::binary_uniform(usize::from(region.log_words()), DEGREE);
    let reduction = channel.reduce_rounds("advice.reduction", &schedule, evaluation)?;
    let mut columns = [F128::default(); SHEET_COLUMNS];
    channel.stream.values_into(&mut columns)?;
    let claim = finish(
        region,
        address,
        bit,
        reduction.point.as_slice(),
        reduction.value,
        &columns,
        &mut channel.transcript,
    )
    .map_err(AdviceError::from)?;
    Ok((evaluation, claim))
}

pub fn verify<T: FieldTranscript<F128>>(
    region: &AdviceRegion,
    address: &[F128],
    bit: &[F128],
    proof: &AdviceReductionProof,
    transcript: &mut T,
) -> Result<(F128, ColumnsClaim), AdviceReductionError> {
    validate_points(region, address, bit)?;
    let reduction = verify_single(
        &instance(region, proof.evaluation),
        &proof.rounds,
        transcript,
    )?;
    let claim = finish(
        region,
        address,
        bit,
        &reduction.challenges,
        reduction.output_claim,
        &proof.columns,
        transcript,
    )?;
    Ok((proof.evaluation, claim))
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "bounded algebraic fixtures fail by panicking"
)]
mod tests {
    use super::*;

    // keep: (d) Genesis streams the same single-instance transcript and static column draw
    #[test]
    fn genesis_stream_matches_single_reduction() {
        use crate::{proof::stream::Stream, transcript::recorded_fixture};
        use binary_jolt_transcript::sumcheck::append_scheduled_round;
        use jolt_sumcheck::grind_round;
        use jolt_transcript::Transcript;

        let region = AdviceRegion {
            start_word: 0,
            capacity_bytes: 256,
            byte_length: 209,
            log_words: 5,
        };
        let zero = F128::zero();
        let address = [zero; 5];
        let bit = [zero; 6];
        let mut prover = recorded_fixture(b"genesis-stream");
        prover.append(&zero);
        let mut bytes = zero.to_raw().to_le_bytes().to_vec();
        let mut proof = SingleSumcheckProof {
            rounds: vec![vec![zero; DEGREE]; address.len()],
            pow_nonces: Vec::new(),
        };
        for (index, round) in proof.rounds.iter().enumerate() {
            bytes.extend([0; 16 * DEGREE]);
            append_scheduled_round(&mut prover, round);
            let mut nonces = Vec::new();
            grind_round::<F128, _>(DEGREE, index, &mut nonces, &mut prover).unwrap();
            for nonce in nonces {
                bytes.extend(nonce.to_le_bytes());
                proof.pow_nonces.push(nonce);
            }
            let _: F128 = prover.challenge().unwrap();
        }
        let at = 72 + bytes.len();
        bytes.extend([0; 16 * SHEET_COLUMNS]);
        let mut reference = recorded_fixture(b"genesis-stream");
        let reduced = verify_single(&instance(&region, zero), &proof, &mut reference).unwrap();
        let expected = finish(
            &region,
            &address,
            &bit,
            &reduced.challenges,
            reduced.output_claim,
            &[zero; SHEET_COLUMNS],
            &mut reference,
        )
        .unwrap();
        let check = |bytes: &[u8]| {
            let mut channel = ProofChannel {
                stream: Stream::new(bytes, 72),
                transcript: recorded_fixture(b"genesis-stream"),
            };
            let (value, claim) = verify_stream(&region, &address, &bit, &mut channel)?;
            channel.stream.finish()?;
            assert_eq!(value, zero);
            assert_eq!(claim, expected);
            assert_eq!(channel.transcript.events(), reference.events());
            Ok::<_, BinaryJoltVerifierError>(())
        };
        check(&bytes).unwrap();
        let _ = bytes.pop();
        assert!(matches!(
            check(&bytes),
            Err(BinaryJoltVerifierError::Wire {
                at: offset,
                error: ProofDecodeError::Truncated,
            }) if offset == at
        ));
    }

    // keep: (c) aligned prefix weight against the Boolean cube sum
    #[test]
    fn aligned_prefix_matches_boolean_cube_sum() {
        for variables in 0..=6 {
            let address: Vec<_> = (0..variables).map(|i| F128::from_raw(7 + 13 * i)).collect();
            let point: Vec<_> = (0..variables).map(|i| F128::from_raw(3 + 17 * i)).collect();
            let domain = 1_u64 << variables;
            for prefix in 0..=domain {
                let expected = (0..prefix)
                    .map(|j| {
                        eq_index(&address, j as usize).unwrap()
                            * eq_index(&point, j as usize).unwrap()
                    })
                    .sum::<F128>();
                assert_eq!(weighted_prefix(&address, &point, prefix, domain), expected);
            }
        }
    }
}
