//! Proving an integer execution in the shared transcript.

use super::*;
use crate::bitz::bridge::committed::CoverageSlot;
#[cfg(all(test, feature = "test-utils"))]
use binary_jolt_arith::BytecodeError;
use std::cell::RefCell;

/// Returns the complete proof bytes for an integer execution.
#[cfg(feature = "test-utils")]
pub fn prove_with_integer<S: BitsCommitmentProver>(
    preprocessing: &ProverPreprocessing<S>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
    backend: &BinaryJoltBackend<F128>,
) -> Result<Vec<u8>, BinaryJoltProverError> {
    prove_with_integer_transcript::<S, BinaryJoltTranscript>(
        preprocessing,
        statement,
        witness,
        backend,
        &CpuBackend,
    )
    .map(|(proof, _)| proof)
}

/// Proves with `proving` and returns the advanced transcript, so recording
/// tests can compare native state.
#[cfg(feature = "test-utils")]
pub fn prove_with_integer_transcript<S: BitsCommitmentProver, T: PreparedTranscript>(
    preprocessing: &ProverPreprocessing<S>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
    backend: &BinaryJoltBackend<F128>,
    proving: &impl ProvingBackend,
) -> Result<(Vec<u8>, T), BinaryJoltProverError> {
    prove_integer_admitted::<S, T>(
        preprocessing,
        statement,
        witness,
        None,
        backend,
        proving,
        &preprocessing.registered_parameters()?,
        |_| {},
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "the CPU kernel registry and the proving backend are separate inputs"
)]
pub(crate) fn prove_integer_admitted<S: BitsCommitmentProver, T: PreparedTranscript>(
    preprocessing: &ProverPreprocessing<S>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
    admission: Option<&WitnessAdmission>,
    backend: &BinaryJoltBackend<F128>,
    proving: &impl ProvingBackend,
    parameters: &S::TraceParameters,
    observe: impl FnMut(&'static str),
) -> Result<(Vec<u8>, T), BinaryJoltProverError> {
    let mut fresh = None;
    let (checked, admission) = match admission {
        Some(admission) if admission.admits(preprocessing, statement, witness)? => (
            admission.checked(preprocessing, statement, witness)?,
            admission,
        ),
        _ => {
            let (checked, admission) = WitnessAdmission::new(preprocessing, statement, witness)?;
            (checked, &*fresh.insert(admission))
        }
    };
    let trace = admission.trace(witness)?;
    let result = prove_integer_checked::<S, T, u64>(
        preprocessing,
        checked,
        witness,
        trace,
        admission.family(),
        backend,
        proving,
        parameters,
        observe,
    );
    super::drop_fresh_admission(fresh);
    result
}

#[expect(
    clippy::too_many_arguments,
    reason = "checked execution inputs and the caller's phase observer"
)]
pub(in crate::prover) fn prove_integer_checked<
    S: BitsCommitmentProver,
    T: PreparedTranscript,
    D: DigitWord,
>(
    preprocessing: &ProverPreprocessing<S>,
    checked: CheckedInputs<'_, S>,
    witness: &BinaryJoltWitness,
    trace: TraceRef<'_, D>,
    family: Option<AdmittedFamily<'_>>,
    backend: &BinaryJoltBackend<F128, D>,
    proving: &impl ProvingBackend,
    parameters: &S::TraceParameters,
    observe: impl FnMut(&'static str),
) -> Result<(Vec<u8>, T), BinaryJoltProverError> {
    prove_integer_checked_in(
        preprocessing,
        checked,
        witness,
        trace,
        family,
        backend,
        proving,
        parameters,
        ProofExecution::new(SourcePreparation::Cpu),
        (),
        observe,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "checked CPU execution data and its observer"
)]
pub(in crate::prover) fn prove_integer_checked_in<
    S: BitsCommitmentProver,
    T: PreparedTranscript,
    D: DigitWord,
>(
    preprocessing: &ProverPreprocessing<S>,
    checked: CheckedInputs<'_, S>,
    witness: &BinaryJoltWitness,
    trace: TraceRef<'_, D>,
    family: Option<AdmittedFamily<'_>>,
    backend: &BinaryJoltBackend<F128, D>,
    proving: &impl ProvingBackend,
    parameters: &S::TraceParameters,
    mut execution: ProofExecution,
    advice: impl ProverAdvice,
    mut observe: impl FnMut(&'static str),
) -> Result<(Vec<u8>, T), BinaryJoltProverError> {
    let log_K_ram = checked.layout().log_K_ram();
    let log_K_ram =
        u8::try_from(log_K_ram).map_err(|_| BinaryJoltProverError::RamDimension { log_K_ram })?;
    install_integer_slot(&mut execution, &checked, witness)?;
    execution.run(|execution| {
        prove_in_execution_with::<S, T, D>(
            preprocessing,
            checked,
            log_K_ram,
            trace,
            family,
            backend,
            proving,
            parameters,
            execution,
            None,
            advice,
            &mut observe,
        )
    })
}

fn install_integer_slot<S: BitsCommitmentProver>(
    execution: &mut ProofExecution,
    checked: &CheckedInputs<'_, S>,
    witness: &BinaryJoltWitness,
) -> Result<(), BinaryJoltProverError> {
    use crate::bitz::front::{shape, IntegerSlot};

    if checked.families().integer_placement().is_none() {
        return Err(shape());
    }
    if checked.families().registration_digest().is_none() {
        return Err(shape());
    }
    let records = Arc::clone(witness.integer_records().ok_or_else(shape)?);
    execution.coverage = Some(CoverageSlot {
        records: Some(records),
        integer: Some(IntegerSlot {
            witness: Some(tracing::info_span!("bitz.witness_clone").in_scope(|| witness.clone())),
            built: RefCell::new(None),
        }),
    });
    Ok(())
}

#[cfg(all(test, feature = "test-utils"))]
#[path = "resident_tests/scale_fixture.rs"]
mod scale_fixture;

#[cfg(all(test, feature = "test-utils"))]
fn trace_record_bytecode(trace: TraceRef<'_, u64>) -> Result<Bytecode, BytecodeError> {
    trace
        .plane_view()
        .bytecode()
        .as_ref()
        .clone()
        .with_continuations()
}

#[cfg(test)]
#[path = "bridged/adversarial_tests.rs"]
mod adversarial_tests;
