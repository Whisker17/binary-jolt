//! Change one native public-proof message. A reference dump locates the absorb
//! even when several messages have identical bytes.

use super::{
    prove_inner, BinaryJoltBackend, BinaryJoltProverError, BinaryJoltWitness, BitsCommitmentProver,
    CpuBackend, ProverPreprocessing, SourcePreparation,
};
use binary_jolt_verifier::{
    error::BinaryJoltVerifierError,
    proof::inspect,
    statement::Statement,
    test_utils::dump::{Dump, Key, Value},
    transcript::{with_recorded_change, RecordedTranscript},
};
use jolt_transcript::TranscriptEvent;
use thiserror::Error;

/// TransparentBits lives in the prover crate, so only this layer can
/// distinguish its erased backend failures.
pub fn rejection_name(error: &BinaryJoltVerifierError) -> String {
    use crate::commitment::transparent::TransparentError;
    use binary_jolt_verifier::test_utils::rejection::{self, Reason};
    if let BinaryJoltVerifierError::Opening(source) = error {
        if let Some(error) = source.downcast_ref::<TransparentError>() {
            return match error {
                TransparentError::Digest => Reason::OpenTransparentDigest,
                TransparentError::Evaluation => Reason::OpenTransparentEvaluation,
                TransparentError::Dimension { .. }
                | TransparentError::RowCount
                | TransparentError::OpeningShape
                | TransparentError::Geometry
                | TransparentError::Points(_) => Reason::OpenTransparentShape,
            }
            .label()
            .into();
        }
    }
    rejection::rejection_name(error)
}

#[derive(Debug, Copy, Clone)]
pub struct Change {
    pub key: Key,
    /// Offset in the encoded message. Fields and lanes are little endian.
    pub byte: usize,
    pub xor: u8,
}

#[derive(Debug, Error)]
pub enum MutantError {
    #[error("unsupported target, invalid byte change or mismatched reference dump")]
    Target,
    #[error("prover stopped: {0}")]
    Prover(#[from] BinaryJoltProverError),
    #[error("prover stopped at an assertion")]
    Assertion,
    #[error("prover did not absorb the requested change")]
    Absorb,
    #[error("mutant decoding failed: {0}")]
    Decode(#[from] BinaryJoltVerifierError),
}

fn message(value: &Value) -> Option<&[u8]> {
    match value {
        Value::Absorb { bytes, .. } if bytes.len() != 8 => Some(bytes),
        _ => None,
    }
}

impl Change {
    fn target(self, reference: &Dump) -> Result<(Option<usize>, &[u8]), MutantError> {
        let mut ordinal = 0;
        for (key, value) in reference {
            if *key == self.key {
                let (at, bytes) = match (key.name, value) {
                    ("whir.leaves" | "whir.siblings", Value::Bytes(bytes)) => {
                        (None, bytes.as_slice())
                    }
                    (
                        "commitment" | "round" | "claimed" | "whir.ood" | "whir.round"
                        | "whir.closing.round" | "whir.root" | "whir.final" | "whir.overflow",
                        _,
                    ) => (Some(ordinal), message(value).ok_or(MutantError::Target)?),
                    _ => return Err(MutantError::Target),
                };
                if self.xor != 0 && self.byte < bytes.len() {
                    return Ok((at, bytes));
                }
                break;
            }
            ordinal += usize::from(message(value).is_some());
        }
        Err(MutantError::Target)
    }

    /// Apply just the wire change to an otherwise honest proof.
    pub fn patch<S: BitsCommitmentProver>(
        self,
        preprocessing: &ProverPreprocessing<S>,
        statement: &Statement,
        proof: &[u8],
        reference: &Dump,
    ) -> Result<Vec<u8>, MutantError> {
        let (_, original) = self.target(reference)?;
        // The public stream sends each absorb (including the eight-byte nonces)
        // and interleaves uncounted Merkle hints in transcript order. Even when
        // a mutant changes later hint lengths, the prefix is still honest.
        let mut start = inspect(proof, preprocessing.verifier(), statement)?.body_offset();
        for (key, value) in reference.iter().take_while(|(key, _)| *key != self.key) {
            match value {
                Value::Absorb { bytes, tag: None } => start += bytes.len(),
                Value::Bytes(bytes) if matches!(key.name, "whir.leaves" | "whir.siblings") => {
                    start += bytes.len();
                }
                _ => {}
            }
        }
        let mut bytes = proof.to_vec();
        let target = bytes
            .get_mut(start..start + original.len())
            .filter(|bytes| *bytes == original)
            .ok_or(MutantError::Target)?;
        target[self.byte] ^= self.xor;
        Ok(bytes)
    }
}

/// The proof agrees with the prover's transcript through the verifier's first
/// failing check. Leaves and siblings are proof-only. Other messages change
/// before the next draw, but the prover retains its original typed claims.
/// No agreement or honest continuation is promised after rejection.
pub fn prove_mutant<S: BitsCommitmentProver>(
    preprocessing: &ProverPreprocessing<S>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
    parameters: &S::TraceParameters,
    reference: &Dump,
    change: Change,
) -> Result<Vec<u8>, MutantError> {
    prove_mutant_recorded(
        preprocessing,
        statement,
        witness,
        parameters,
        reference,
        change,
    )
    .map(|(proof, _)| proof)
}

/// As in [`prove_mutant`], retaining the tape for prefix and decoded nonce checks.
pub fn prove_mutant_recorded<S: BitsCommitmentProver>(
    preprocessing: &ProverPreprocessing<S>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
    parameters: &S::TraceParameters,
    reference: &Dump,
    change: Change,
) -> Result<(Vec<u8>, RecordedTranscript), MutantError> {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    let (at, original) = change.target(reference)?;
    let run = || {
        prove_inner::<S, RecordedTranscript>(
            preprocessing,
            statement,
            witness,
            None,
            &BinaryJoltBackend::optimized(),
            &CpuBackend,
            parameters,
            SourcePreparation::Cpu,
            |_| {},
        )
    };
    let (proof, tape) = catch_unwind(AssertUnwindSafe(|| match at {
        Some(at) => with_recorded_change(at, change.byte, &[change.xor], run),
        None => run(),
    }))
    .map_err(|_| MutantError::Assertion)??;
    if let Some(at) = at {
        let observed = tape
            .events()
            .iter()
            .filter_map(|event| match event {
                TranscriptEvent::Absorb(bytes) if bytes.len() != 8 => Some(bytes),
                _ => None,
            })
            .nth(at);
        let mut expected = original.to_vec();
        expected[change.byte] ^= change.xor;
        if observed != Some(&expected) {
            return Err(MutantError::Absorb);
        }
    }
    Ok((
        change.patch(preprocessing, statement, &proof, reference)?,
        tape,
    ))
}
