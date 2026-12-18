use super::prove_with_input;
use crate::backend::BinaryJoltBackend;
use crate::commitment::BitsCommitmentProver;
use crate::error::BinaryJoltProverError;
use crate::plane::BinaryJoltWitness;
use crate::prover::{advice::CommittedAdvice, ProverPreprocessing, ProvingBackend};
use binary_jolt_verifier::advice::AdviceError;
use binary_jolt_verifier::statement::Statement;
use binary_jolt_verifier::transcript::BinaryJoltTranscript;
use jolt_field::F128;

/// Admits a wide trace with committed genesis advice and proves it with `proving`.
pub(in crate::prover) fn prove_advised<S: BitsCommitmentProver>(
    preprocessing: &ProverPreprocessing<S>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
    backend: &BinaryJoltBackend<F128>,
    proving: &impl ProvingBackend,
    bytes: &[u8],
) -> Result<Vec<u8>, BinaryJoltProverError> {
    let advice = CommittedAdvice::new_with_backend::<BinaryJoltTranscript>(
        &statement.device.memory_layout,
        bytes,
        proving,
    )?;
    let replay = advice
        .replay()
        .ok_or(BinaryJoltProverError::Advice(AdviceError::Replay))?;
    prove_with_input::<S, BinaryJoltTranscript, _>(
        preprocessing,
        statement,
        witness,
        backend,
        proving,
        None,
        Some(&replay),
        &preprocessing.registered_parameters()?,
        move |checked, parameter_set| Ok(advice.single(checked, parameter_set, 1)?),
        |_| {},
    )
    .map(|(proof, _)| proof)
}
