use crate::{
    commitment::BitsCommitmentProver,
    error::BinaryJoltProverError,
    prover::advice::{ProofHeader, ProverAdvice},
};
use binary_jolt_transcript::schedule::Output;
use binary_jolt_verifier::{
    bitz::bigint::BigintHeader, commitment::BitsWire, proof::write_header, statement::CheckedInputs,
};

pub(super) fn start<S: BitsCommitmentProver>(
    checked: &CheckedInputs<'_, S>,
    advice: &impl ProverAdvice,
    bits: &S::Commitment,
    wire: &mut Output,
) -> Result<(), BinaryJoltProverError> {
    match advice.header() {
        ProofHeader::Staged(bytes) => wire.append("proof.header", "header", bytes),
        ProofHeader::Execution(binding) => {
            let families = checked.families();
            let counts = BigintHeader {
                counts: families
                    .bigint_placement()
                    .map_or_else(Default::default, |placement| *placement.counts()),
                integer_counts: families
                    .integer_placement()
                    .map_or_else(Default::default, |placement| *placement.counts()),
            };
            write_header(checked, binding, &counts, |label, kind, bytes| {
                wire.append(label, kind, bytes);
            })?;
        }
    }
    bits.send_commitment(|root, samples| {
        wire.append("trace.commitment", "digest", root);
        wire.fields("trace.commitment.samples", samples);
    });
    Ok(())
}
