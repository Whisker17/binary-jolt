use super::admission::AdmissionRows;
use super::advice::{GenesisAdvice, ImportedAdvice};
use super::*;
use binary_jolt_arith::Configuration;
use binary_jolt_verifier::advice::CheckedAdvisedExecution;

/// Proves Single or First from the one owned genesis source and its common binding.
#[expect(
    clippy::too_many_arguments,
    reason = "the chunk's statement, witness, cached admission, execution configuration and one-shot source"
)]
pub(crate) fn prove_admitted_with_advice<S: BitsCommitmentProver>(
    preprocessing: &ProverPreprocessing<S>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
    admission: Option<&WitnessAdmission>,
    backend: &BinaryJoltBackend<F128>,
    proving: &impl ProvingBackend,
    parameters: &S::TraceParameters,
    preparation: SourcePreparation,
    advice: GenesisAdvice,
    mut observe: impl FnMut(&'static str),
) -> Result<Vec<u8>, BinaryJoltProverError> {
    observe("admit");
    preprocessing.verifier().check_advice_profile(true)?;
    preprocessing
        .verifier()
        .admit_default_integer_route(statement, witness.trace_exponent()?)?;
    admit_advised_preparation(&preparation, statement, witness.layout().configuration())?;
    let fresh;
    let (checked, admission) = match admission {
        Some(admission)
            if admission.admits_advised(preprocessing, statement, witness, advice.context())? =>
        {
            (
                admission.checked_advised(preprocessing, statement, witness)?,
                admission,
            )
        }
        _ => {
            let (checked, admission) = match advice.replay() {
                Some(replay) => WitnessAdmission::new_genesis(
                    preprocessing,
                    statement,
                    witness,
                    replay,
                    advice.context(),
                    AdmissionRows::Supplied,
                )?,
                None => WitnessAdmission::new_resident_genesis(
                    preprocessing,
                    statement,
                    witness,
                    advice.context(),
                    AdmissionRows::Supplied,
                )?,
            };
            fresh = admission;
            (checked, &fresh)
        }
    };
    prove_checked_execution(
        preprocessing,
        checked,
        witness,
        admission,
        backend,
        proving,
        parameters,
        preparation,
        advice,
        observe,
    )
}

/// Proves Single or First while taking ownership of the narrow witness so
/// admission can reuse its `BitsRow` slab in place.
#[expect(
    clippy::too_many_arguments,
    reason = "the chunk's statement, owned witness, cached admission, execution configuration and one-shot source"
)]
pub(crate) fn prove_admitted_with_advice_owned<S: BitsCommitmentProver>(
    preprocessing: &ProverPreprocessing<S>,
    statement: &Statement,
    witness: BinaryJoltWitness,
    admission: Option<WitnessAdmission>,
    backend: &BinaryJoltBackend<F128>,
    proving: &impl ProvingBackend,
    parameters: &S::TraceParameters,
    preparation: SourcePreparation,
    advice: GenesisAdvice,
    retire: impl FnOnce(WitnessAdmission, BinaryJoltWitness),
) -> Result<Vec<u8>, BinaryJoltProverError> {
    let _prove = tracing::info_span!("rv64i.prove").entered();
    if matches!(&witness.trace, WitnessTrace::Wide(_)) {
        return prove_admitted_with_advice(
            preprocessing,
            statement,
            &witness,
            admission.as_ref(),
            backend,
            proving,
            parameters,
            preparation,
            advice,
            |_| {},
        );
    }
    preprocessing.verifier().check_advice_profile(true)?;
    preprocessing
        .verifier()
        .admit_default_integer_route(statement, witness.trace_exponent()?)?;
    admit_advised_preparation(&preparation, statement, witness.layout().configuration())?;
    let (checked, witness, admission) = match admission {
        Some(admission)
            if admission.admits_advised(
                preprocessing,
                statement,
                &witness,
                advice.context(),
            )? =>
        {
            let checked = admission.checked_advised(preprocessing, statement, &witness)?;
            let (witness, admission) = admission.share_family_rows(witness)?;
            (checked, witness, admission)
        }
        _ => match advice.replay() {
            Some(replay) => WitnessAdmission::admit_genesis_for_prove(
                preprocessing,
                statement,
                witness,
                replay,
                advice.context(),
            )?,
            None => WitnessAdmission::admit_resident_genesis_for_prove(
                preprocessing,
                statement,
                witness,
                advice.context(),
            )?,
        },
    };
    let result = prove_checked_execution(
        preprocessing,
        checked,
        &witness,
        &admission,
        backend,
        proving,
        parameters,
        preparation,
        advice,
        |_| {},
    );
    retire(admission, witness);
    result
}

#[expect(
    clippy::too_many_arguments,
    reason = "the imported chunk, its owned witness, public execution binding and the proof's execution"
)]
pub(crate) fn prove_admitted_imported_owned<S: BitsCommitmentProver>(
    preprocessing: &ProverPreprocessing<S>,
    statement: &Statement,
    witness: BinaryJoltWitness,
    admission: Option<WitnessAdmission>,
    backend: &BinaryJoltBackend<F128>,
    proving: &impl ProvingBackend,
    parameters: &S::TraceParameters,
    preparation: SourcePreparation,
    context: Arc<CheckedAdvisedExecution>,
    retire: impl FnOnce(WitnessAdmission, BinaryJoltWitness),
) -> Result<Vec<u8>, BinaryJoltProverError> {
    let _prove = tracing::info_span!("rv64i.prove").entered();
    if matches!(&witness.trace, WitnessTrace::Wide(_)) {
        return prove_admitted_imported_with_snapshots(
            preprocessing,
            statement,
            &witness,
            admission.as_ref(),
            backend,
            proving,
            parameters,
            preparation,
            context,
            |_| {},
        );
    }
    preprocessing.verifier().check_advice_profile(true)?;
    preprocessing
        .verifier()
        .admit_default_integer_route(statement, witness.trace_exponent()?)?;
    admit_advised_preparation(&preparation, statement, witness.layout().configuration())?;
    let (checked, witness, admission) = match admission {
        Some(admission)
            if admission.admits_advised(preprocessing, statement, &witness, &context)? =>
        {
            let checked = admission.checked_advised(preprocessing, statement, &witness)?;
            let (witness, admission) = admission.share_family_rows(witness)?;
            (checked, witness, admission)
        }
        _ => {
            WitnessAdmission::admit_imported_for_prove(preprocessing, statement, witness, &context)?
        }
    };
    let advice = ImportedAdvice::new(context);
    let result = prove_checked_execution(
        preprocessing,
        checked,
        &witness,
        &admission,
        backend,
        proving,
        parameters,
        preparation,
        advice,
        |_| {},
    );
    retire(admission, witness);
    result
}

#[expect(
    clippy::too_many_arguments,
    reason = "the imported chunk, its public execution binding and the proof's execution"
)]
#[cfg(feature = "test-utils")]
pub fn prove_admitted_imported<S: BitsCommitmentProver>(
    preprocessing: &ProverPreprocessing<S>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
    admission: Option<&WitnessAdmission>,
    backend: &BinaryJoltBackend<F128>,
    proving: &impl ProvingBackend,
    parameters: &S::TraceParameters,
    context: Arc<CheckedAdvisedExecution>,
    observe: impl FnMut(&'static str),
) -> Result<Vec<u8>, BinaryJoltProverError> {
    prove_admitted_imported_with_snapshots(
        preprocessing,
        statement,
        witness,
        admission,
        backend,
        proving,
        parameters,
        SourcePreparation::Cpu,
        context,
        observe,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "the imported chunk, its public execution binding and the proof's execution"
)]
pub(crate) fn prove_admitted_imported_with_snapshots<S: BitsCommitmentProver>(
    preprocessing: &ProverPreprocessing<S>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
    admission: Option<&WitnessAdmission>,
    backend: &BinaryJoltBackend<F128>,
    proving: &impl ProvingBackend,
    parameters: &S::TraceParameters,
    preparation: SourcePreparation,
    context: Arc<CheckedAdvisedExecution>,
    mut observe: impl FnMut(&'static str),
) -> Result<Vec<u8>, BinaryJoltProverError> {
    observe("admit");
    preprocessing.verifier().check_advice_profile(true)?;
    preprocessing
        .verifier()
        .admit_default_integer_route(statement, witness.trace_exponent()?)?;
    admit_advised_preparation(&preparation, statement, witness.layout().configuration())?;
    let fresh;
    let (checked, admission) = match admission {
        Some(admission)
            if admission.admits_advised(preprocessing, statement, witness, &context)? =>
        {
            (
                admission.checked_advised(preprocessing, statement, witness)?,
                admission,
            )
        }
        _ => {
            let (checked, admission) = WitnessAdmission::new_imported(
                preprocessing,
                statement,
                witness,
                &context,
                AdmissionRows::Supplied,
            )?;
            fresh = admission;
            (checked, &fresh)
        }
    };
    let advice = ImportedAdvice::new(context);
    prove_checked_execution(
        preprocessing,
        checked,
        witness,
        admission,
        backend,
        proving,
        parameters,
        preparation,
        advice,
        observe,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "checked execution inputs and the proof header"
)]
pub(super) fn prove_checked_execution<S: BitsCommitmentProver>(
    preprocessing: &ProverPreprocessing<S>,
    checked: CheckedInputs<'_, S>,
    witness: &BinaryJoltWitness,
    admission: &WitnessAdmission,
    backend: &BinaryJoltBackend<F128>,
    proving: &impl ProvingBackend,
    parameters: &S::TraceParameters,
    preparation: SourcePreparation,
    advice: impl ProverAdvice,
    observe: impl FnMut(&'static str),
) -> Result<Vec<u8>, BinaryJoltProverError> {
    let trace = admission.trace(witness)?;
    if checked.layout().configuration().xbigint() {
        return bigint::prove_checked::<S, BinaryJoltTranscript, u64>(
            preprocessing,
            (checked, admission.log_K_ram(), trace, admission.family()),
            backend,
            proving,
            parameters,
            advice,
            observe,
        )
        .map(|(proof, _)| proof);
    }
    let execution = ProofExecution::new(preparation);
    if checked.layout().configuration().m() {
        return execution::bridged::prove_integer_checked_in::<S, BinaryJoltTranscript, u64>(
            preprocessing,
            checked,
            witness,
            trace,
            admission.family(),
            backend,
            proving,
            parameters,
            execution,
            advice,
            observe,
        )
        .map(|(proof, _)| proof);
    }
    execution
        .run(|execution| {
            prove_in_execution_with::<S, BinaryJoltTranscript, u64>(
                preprocessing,
                checked,
                admission.log_K_ram(),
                trace,
                admission.family(),
                backend,
                proving,
                parameters,
                execution,
                None,
                advice,
                observe,
            )
        })
        .map(|(proof, _)| proof)
}

/// Refuses a device preparation before the transcript when it cannot prove an
/// advised proof. Continuation replay supports M and bigint records, and
/// Single replay supports M. [`prove_checked_execution`] refuses device integer
/// records when the checked proof cannot take replay.
#[expect(
    clippy::unnecessary_wraps,
    reason = "only a device preparation can refuse"
)]
pub(super) fn admit_advised_preparation(
    preparation: &SourcePreparation,
    statement: &Statement,
    configuration: Configuration,
) -> Result<(), BinaryJoltProverError> {
    let _ = (preparation, statement, configuration);
    Ok(())
}
