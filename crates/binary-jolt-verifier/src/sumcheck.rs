//! Admission of ordinary compressed proofs against their public degree schedule.

use binary_jolt_transcript::sumcheck::{append_scheduled_round, BinaryDegreeSchedule};
use jolt_field::F128;
use jolt_poly::{eval_round_wire, WireFormat};
use jolt_sumcheck::{
    round_pow_bits, BooleanHypercube, CompressedSumcheckProof, DegreeSchedule, EvaluationClaim,
    MemberDegrees, SumcheckError, SumcheckVerifier,
};
use jolt_transcript::FieldTranscript;

use crate::error::ProofDecodeError;

mod stream;
pub use stream::SlotReduction;

/// A component verifier's compressed rounds. Execution proofs read each round
/// and its nonce directly through the transcript channel.
#[derive(Clone, Copy)]
pub enum RoundEvidence<'a> {
    Owned(&'a CompressedSumcheckProof<F128>),
}

impl RoundEvidence<'_> {
    pub(crate) fn reduce<T: FieldTranscript<F128>>(
        self,
        degrees: &DegreeSchedule,
        claimed_sum: F128,
        transcript: &mut T,
    ) -> Result<EvaluationClaim<F128>, SumcheckError<F128>> {
        let Self::Owned(proof) = self;
        SumcheckVerifier::verify_compressed_scheduled(
            claimed_sum,
            degrees,
            proof,
            BooleanHypercube,
            transcript,
        )
    }

    pub(crate) fn validate<T: FieldTranscript<F128>>(
        &self,
        degrees: &DegreeSchedule,
    ) -> Result<(), SumcheckError<F128>> {
        let Self::Owned(proof) = *self;
        SumcheckVerifier::validate_compressed_scheduled::<F128, T>(degrees, proof)
    }
}

pub fn degree_schedule(widths: &[usize]) -> Result<DegreeSchedule, SumcheckError<F128>> {
    if widths.contains(&0) {
        return Err(SumcheckError::ZeroBatchDegree {
            max_num_vars: widths.len(),
        });
    }
    DegreeSchedule::binary_batched(
        widths.len(),
        [MemberDegrees {
            degree: widths.iter().copied().max().unwrap_or(1),
            windows: vec![(0, widths.to_vec())],
        }],
    )
}

pub fn validate_widths<T: FieldTranscript<F128>>(
    proof: &CompressedSumcheckProof<F128>,
    widths: &[usize],
) -> Result<(), SumcheckError<F128>> {
    SumcheckVerifier::validate_compressed_scheduled::<F128, T>(&degree_schedule(widths)?, proof)
}

pub fn validate_ordinary<T: FieldTranscript<F128>>(
    proof: &CompressedSumcheckProof<F128>,
    rounds: usize,
    degree: usize,
) -> Result<(), SumcheckError<F128>> {
    SumcheckVerifier::validate_compressed_scheduled::<F128, T>(
        &DegreeSchedule::binary_uniform(rounds, degree),
        proof,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        error::BinaryJoltVerifierError,
        proof::stream::{Channel, Stream},
        transcript::{recorded_fixture, BinaryJoltVerifierTranscript},
    };
    use jolt_poly::CompressedPoly;
    use jolt_sumcheck::grind_round;

    // keep: (e) equal total lengths cannot move a nonce across a round boundary
    #[test]
    #[expect(clippy::unwrap_used, reason = "fixed schedules and fixture grinds")]
    fn equal_length_with_different_round_widths() {
        let label = b"scheduled-round-widths";
        let mut prover = recorded_fixture(label);
        let mut bytes = Vec::new();
        let mut proof = CompressedSumcheckProof {
            round_polynomials: Vec::new(),
            pow_nonces: Vec::new(),
        };
        for (index, width) in [1, 2].into_iter().enumerate() {
            let coefficients = vec![F128::from_raw((1 << 127) | u128::from(u64::MAX)); width];
            bytes.extend(
                coefficients
                    .iter()
                    .flat_map(|value| value.to_raw().to_le_bytes()),
            );
            append_scheduled_round(&mut prover, &coefficients);
            let mut nonces = Vec::new();
            grind_round::<F128, _>(width, index, &mut nonces, &mut prover).unwrap();
            bytes.extend(nonces.iter().copied().flat_map(u64::to_le_bytes));
            proof.pow_nonces.extend(nonces);
            proof
                .round_polynomials
                .push(CompressedPoly::new(coefficients));
            let _: F128 = prover.challenge().unwrap();
        }
        let result = validate_widths::<BinaryJoltVerifierTranscript<'static>>(&proof, &[2, 1]);
        assert!(matches!(
            result,
            Err(SumcheckError::WrongRoundWidth {
                round: 0,
                expected: 2,
                got: 1
            })
        ));

        let verify = |widths: &[usize]| {
            let mut channel = Channel {
                stream: Stream::new(&bytes, 0),
                transcript: recorded_fixture(label),
            };
            let schedule = degree_schedule(widths).unwrap();
            let _claim = channel.reduce_rounds("memory.value", &schedule, F128::default())?;
            channel.stream.finish()
        };
        verify(&[1, 2]).unwrap();
        assert!(matches!(
            verify(&[2, 1]),
            Err(BinaryJoltVerifierError::Wire {
                at: 32,
                error: ProofDecodeError::ProofShape,
            })
        ));
    }
}
