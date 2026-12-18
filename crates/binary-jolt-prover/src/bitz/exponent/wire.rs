//! A component proof has a local writer. In an execution, both members of
//! a shared tick borrow the same stream at their scheduled transcript calls.

use binary_jolt_transcript::schedule::Output;
use binary_jolt_verifier::{
    bitz::exponent::{proof::ProofWriter, BitzError},
    grinding::GrindBits,
};
use jolt_field::F128;

/// Writes each BitZ message once, to the execution stream or the standalone component.
pub struct Messages<'a> {
    writer: &'a mut ProofWriter,
    output: Option<&'a mut Output>,
}

impl<'a> Messages<'a> {
    pub fn new(writer: &'a mut ProofWriter, output: Option<&'a mut Output>) -> Self {
        Self { writer, output }
    }

    pub(super) fn borrow(&mut self) -> Messages<'_> {
        Messages::new(self.writer, self.output.as_deref_mut())
    }

    pub fn fields(&mut self, label: &'static str, values: &[F128]) {
        if let Some(out) = self.output.as_deref_mut() {
            if !values.is_empty() {
                out.fields(label, values);
            }
        } else {
            self.writer.values(values);
        }
    }

    pub fn nonce(&mut self, bits: u32, nonce: Option<u64>) -> Result<(), BitzError> {
        let Some(out) = self.output.as_deref_mut() else {
            return self.writer.nonce(bits, nonce);
        };
        match (bits, nonce) {
            (0, None) => Ok(()),
            (bits, Some(word)) if GrindBits::new(bits).is_some_and(|b| word < b.nonce_bound()) => {
                out.append("bitz.grind", "nonce", &word.to_le_bytes());
                Ok(())
            }
            _ => Err(BitzError::Grind),
        }
    }
}

#[cfg(not(target_os = "zkvm"))]
pub(super) use shared::TickRecorder;

#[cfg(not(target_os = "zkvm"))]
mod shared {
    use super::{Messages, F128};
    use binary_jolt_transcript::sumcheck::BINARY_ROUND_ENCODING;
    use jolt_poly::UnivariatePoly;
    use jolt_sumcheck::{
        round_pow_bits, ClearSumcheckRecorder, CompressedSumcheckProof, RecordedSumcheck,
        RoundEncoding, SumcheckError, SumcheckRecorder,
    };
    use jolt_transcript::{FieldTranscript, ProverTranscript, Transcript};

    pub(crate) struct TickRecorder<'a> {
        messages: Messages<'a>,
        round: usize,
    }

    impl<'a> TickRecorder<'a> {
        pub(in crate::bitz::exponent) fn new(messages: Messages<'a>) -> Self {
            Self { messages, round: 0 }
        }
    }

    impl SumcheckRecorder<F128> for TickRecorder<'_> {
        type Proof = CompressedSumcheckProof<F128>;

        fn absorb_input_claims<T: Transcript>(&mut self, claims: &[F128], transcript: &mut T) {
            ClearSumcheckRecorder::new().absorb_input_claims(claims, transcript);
        }

        fn absorb_round<T>(
            &mut self,
            polynomial: &UnivariatePoly<F128>,
            degree: usize,
            transcript: &mut T,
        ) -> Result<F128, SumcheckError<F128>>
        where
            T: FieldTranscript<F128> + ProverTranscript,
        {
            self.absorb_round_with_encoding(polynomial, degree, BINARY_ROUND_ENCODING, transcript)
        }

        fn absorb_round_with_encoding<T>(
            &mut self,
            polynomial: &UnivariatePoly<F128>,
            degree: usize,
            encoding: RoundEncoding,
            transcript: &mut T,
        ) -> Result<F128, SumcheckError<F128>>
        where
            T: FieldTranscript<F128> + ProverTranscript,
        {
            // The upstream recorder owns scheduled compression, padding and grinding.
            // Drain each completed round before either member can bind the next one.
            let mut recorder = ClearSumcheckRecorder::new();
            let challenge =
                recorder.absorb_round_with_encoding(polynomial, degree, encoding, transcript)?;
            let proof = recorder.finish(&[], transcript)?.proof;
            let [round] = proof.round_polynomials.as_slice() else {
                return Err(SumcheckError::WrongNumberOfRounds {
                    expected: 1,
                    got: proof.round_polynomials.len(),
                });
            };
            self.messages
                .fields("bitz.keccak.round", round.coeffs_except_linear_term());
            let bits = round_pow_bits::<F128, T>(degree)?;
            self.messages
                .nonce(bits, proof.pow_nonces.first().copied())
                .map_err(|_| SumcheckError::ProofOfWorkRejected { round: self.round })?;
            self.round += 1;
            Ok(challenge)
        }

        fn finish<T>(
            self,
            outputs: &[F128],
            transcript: &mut T,
        ) -> Result<RecordedSumcheck<F128, Self::Proof>, SumcheckError<F128>>
        where
            T: FieldTranscript<F128> + ProverTranscript,
        {
            ClearSumcheckRecorder::new().finish(outputs, transcript)
        }
    }
}
