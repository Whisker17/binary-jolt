use super::admission::{admit_typed_with_records, AdmissionRows, IntegerAdmission};
use super::{
    advice::{CommittedAdvice, StagedHeader},
    *,
};
use binary_jolt_verifier::advice::AdviceError;

/// Prove a standalone execution with a kind-5 header. The verifier must
/// supply the integer declarations separately through `VerifyRequest::staged`.
pub fn prove_staged<S: BitsCommitmentProver>(
    preprocessing: &ProverPreprocessing<S>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
    backend: &BinaryJoltBackend,
) -> Result<Vec<u8>, BinaryJoltProverError> {
    let _prove = tracing::info_span!("rv64i.prove").entered();
    preprocessing.verifier().check_advice_profile(false)?;
    preprocessing
        .verifier()
        .admit_default_integer_route(statement, witness.trace_exponent()?)?;
    let parameters = preprocessing.registered_parameters()?;
    if witness.layout().configuration().xbigint() && matches!(&witness.trace, WitnessTrace::Wide(_))
    {
        return bigint::prove_with_input::<S, BinaryJoltTranscript, _>(
            preprocessing,
            statement,
            witness,
            backend,
            &CpuBackend,
            None,
            None,
            &parameters,
            |checked, _| StagedHeader::new(checked),
            |_| {},
        )
        .map(|(proof, _)| proof);
    }
    let (checked, admission) = WitnessAdmission::new(preprocessing, statement, witness)?;
    let header = StagedHeader::new(&checked)?;
    genesis::prove_checked_execution(
        preprocessing,
        checked,
        witness,
        &admission,
        backend,
        &CpuBackend,
        &parameters,
        SourcePreparation::Cpu,
        header,
        |_| {},
    )
}

/// Proves a committed-program Single with a prover-selected untrusted genesis stream.
pub fn prove_with_untrusted_advice<S: BitsCommitmentProver>(
    preprocessing: &ProverPreprocessing<S>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
    backend: &BinaryJoltBackend<F128>,
    bytes: &[u8],
) -> Result<Vec<u8>, BinaryJoltProverError> {
    prove_with_untrusted_advice_in(
        preprocessing,
        statement,
        witness,
        backend,
        &CpuBackend,
        bytes,
        SourcePreparation::Cpu,
    )
}

/// [`prove_with_untrusted_advice`] with `proving` handling advice commitment,
/// reduction and opening. `preparation` selects where the source groups decode.
pub fn prove_with_untrusted_advice_in<S: BitsCommitmentProver>(
    preprocessing: &ProverPreprocessing<S>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
    backend: &BinaryJoltBackend<F128>,
    proving: &impl ProvingBackend,
    bytes: &[u8],
    preparation: SourcePreparation,
) -> Result<Vec<u8>, BinaryJoltProverError> {
    let _prove = tracing::info_span!("rv64i.prove").entered();
    binary_jolt_verifier::advice::check_context(
        preprocessing.verifier(),
        statement,
        witness.trace_exponent()?,
    )?;
    preprocessing
        .verifier()
        .admit_default_integer_route(statement, witness.trace_exponent()?)?;
    genesis::admit_advised_preparation(&preparation, statement, witness.layout().configuration())?;
    if witness.layout().configuration().xbigint() && matches!(&witness.trace, WitnessTrace::Wide(_))
    {
        return bigint::prove_advised(preprocessing, statement, witness, backend, proving, bytes);
    }
    let advice = CommittedAdvice::new_with_backend::<BinaryJoltTranscript>(
        &statement.device.memory_layout,
        bytes,
        proving,
    )?;
    let replay = advice
        .replay()
        .ok_or(BinaryJoltProverError::Advice(AdviceError::Replay))?;
    let (checked, mut admission) =
        WitnessAdmission::new_with_advice(preprocessing, statement, witness, Some(&replay))?;
    let parameters = preprocessing.registered_parameters()?;
    let advice = advice.single(&checked, S::transcript_parameter_set(&parameters), 1)?;
    admission.bind_genesis(&replay, advice.context())?;
    prove_admitted_with_advice(
        preprocessing,
        statement,
        witness,
        Some(&admission),
        backend,
        proving,
        &parameters,
        preparation,
        advice,
        |_| {},
    )
}

/// Proves with `proving`, the general entry. Uses `admission` when it was
/// computed for this witness and statement and admits them here otherwise; a
/// pipeline admits each chunk on its producer thread, so the proof starts at
/// commitment. `preparation` selects where the source groups decode.
#[expect(
    clippy::too_many_arguments,
    reason = "the statement, its witness and admission, and the proof's execution"
)]
pub fn prove_admitted_in<S: BitsCommitmentProver>(
    preprocessing: &ProverPreprocessing<S>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
    admission: Option<&WitnessAdmission>,
    backend: &BinaryJoltBackend,
    proving: &impl ProvingBackend,
    parameters: &S::TraceParameters,
    preparation: SourcePreparation,
    observe: impl FnMut(&'static str),
) -> Result<Vec<u8>, BinaryJoltProverError> {
    prove_inner::<S, BinaryJoltTranscript>(
        preprocessing,
        statement,
        witness,
        admission,
        backend,
        proving,
        parameters,
        preparation,
        observe,
    )
    .map(|(proof, _)| proof)
}

/// Consumes a narrow host witness so a family commitment can reuse its native rows in place.
/// The observer receives the phase boundaries of [`prove_admitted_in`].
pub fn prove_owned<S: BitsCommitmentProver>(
    preprocessing: &ProverPreprocessing<S>,
    statement: &Statement,
    witness: BinaryJoltWitness,
    backend: &BinaryJoltBackend,
    proving: &impl ProvingBackend,
    observe: impl FnMut(&'static str),
) -> Result<Vec<u8>, BinaryJoltProverError> {
    prove_cpu_owned(
        preprocessing,
        statement,
        witness,
        None,
        backend,
        proving,
        &preprocessing.registered_parameters()?,
        observe,
        |admission, witness| {
            let _drop = tracing::info_span!("rv64i.witness_drop").entered();
            // Release bits inline and defer only unshared replay columns.
            #[cfg(target_os = "linux")]
            let columns = match &witness.trace {
                WitnessTrace::Narrow(trace)
                    if statement.continuation.is_none() && witness.cycle_count() >= 1 << 20 =>
                {
                    trace.trace.column_identity().upgrade()
                }
                _ => None,
            };
            drop(admission);
            drop(witness);
            #[cfg(target_os = "linux")]
            if let Some(columns) = columns.and_then(Arc::into_inner) {
                execution::defer_drop(columns);
            }
        },
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "the CPU kernel registry and the proving backend are separate inputs"
)]
pub(crate) fn prove_cpu_owned<S: BitsCommitmentProver>(
    preprocessing: &ProverPreprocessing<S>,
    statement: &Statement,
    witness: BinaryJoltWitness,
    admission: Option<WitnessAdmission>,
    backend: &BinaryJoltBackend,
    proving: &impl ProvingBackend,
    parameters: &S::TraceParameters,
    mut observe: impl FnMut(&'static str),
    retire: impl FnOnce(WitnessAdmission, BinaryJoltWitness),
) -> Result<Vec<u8>, BinaryJoltProverError> {
    if matches!(&witness.trace, WitnessTrace::Wide(_)) {
        return prove_admitted_in(
            preprocessing,
            statement,
            &witness,
            admission.as_ref(),
            backend,
            proving,
            parameters,
            SourcePreparation::Cpu,
            observe,
        );
    }
    let _prove = tracing::info_span!("rv64i.prove").entered();
    observe("admit");
    preprocessing.verifier().check_advice_profile(false)?;
    preprocessing
        .verifier()
        .admit_default_integer_route(statement, witness.trace_exponent()?)?;
    let configuration = witness.layout().configuration();
    let (checked, witness, admission) = match admission {
        Some(admission) if admission.admits(preprocessing, statement, &witness)? => {
            let checked = admission.checked(preprocessing, statement, &witness)?;
            let (witness, admission) = admission.share_family_rows(witness)?;
            (checked, witness, admission)
        }
        _ => WitnessAdmission::admit_for_prove(preprocessing, statement, witness)?,
    };
    let result = if configuration.xbigint() {
        bigint::prove_checked::<S, BinaryJoltTranscript, u64>(
            preprocessing,
            (
                checked,
                admission.log_K_ram(),
                admission.trace(&witness)?,
                admission.family(),
            ),
            backend,
            proving,
            parameters,
            (),
            observe,
        )
        .map(|(proof, _)| proof)
    } else if configuration.m() {
        execution::bridged::prove_integer_checked::<S, BinaryJoltTranscript, u64>(
            preprocessing,
            checked,
            &witness,
            admission.trace(&witness)?,
            admission.family(),
            backend,
            proving,
            parameters,
            observe,
        )
        .map(|(proof, _)| proof)
    } else {
        let trace = admission.trace(&witness)?;
        ProofExecution::new(SourcePreparation::Cpu)
            .run(|execution| {
                prove_in_execution(
                    preprocessing,
                    checked,
                    admission.log_K_ram(),
                    trace,
                    admission.family(),
                    backend,
                    proving,
                    parameters,
                    execution,
                    None::<BinaryJoltTranscript>,
                    &mut observe,
                )
            })
            .map(|(proof, _)| proof)
    };
    retire(admission, witness);
    result
}

#[expect(
    clippy::too_many_arguments,
    reason = "the statement, its witness and admission, and the proof's execution"
)]
pub(super) fn prove_inner<S: BitsCommitmentProver, T: PreparedTranscript>(
    preprocessing: &ProverPreprocessing<S>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
    admission: Option<&WitnessAdmission>,
    backend: &BinaryJoltBackend,
    proving: &impl ProvingBackend,
    parameters: &S::TraceParameters,
    preparation: SourcePreparation,
    mut observe: impl FnMut(&'static str),
) -> Result<(Vec<u8>, T), BinaryJoltProverError> {
    let _prove = tracing::info_span!("rv64i.prove").entered();
    observe("admit");
    preprocessing.verifier().check_advice_profile(false)?;
    preprocessing
        .verifier()
        .admit_default_integer_route(statement, witness.trace_exponent()?)?;
    let configuration = witness.layout().configuration();
    let bigint = configuration.xbigint();
    if bigint && matches!(&witness.trace, WitnessTrace::Wide(_)) {
        return bigint::prove_with_input::<S, T, _>(
            preprocessing,
            statement,
            witness,
            backend,
            proving,
            None,
            None,
            parameters,
            |_, _| Ok(()),
            observe,
        );
    }
    if configuration.m() && !bigint {
        return prove_integer_admitted::<S, T>(
            preprocessing,
            statement,
            witness,
            admission,
            backend,
            proving,
            parameters,
            &mut observe,
        );
    }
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
    let result = if bigint {
        bigint::prove_checked(
            preprocessing,
            (checked, admission.log_K_ram(), trace, admission.family()),
            backend,
            proving,
            parameters,
            (),
            observe,
        )
    } else {
        let execution = ProofExecution::new(preparation);
        execution.run(|execution| {
            prove_in_execution(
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
                &mut observe,
            )
        })
    };
    execution::drop_fresh_admission(fresh);
    result
}

/// Proves with `proving` a host witness whose packed replay indices require `u128`.
/// Retains the wide packed indices while recoding address indicators at the
/// selected family layout. Rejects a narrow witness; ordinary narrow witnesses
/// use [`prove`]. Multi-sheet layouts require kernels supporting their full width.
pub fn prove_wide<S: BitsCommitmentProver>(
    preprocessing: &ProverPreprocessing<S>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
    backend: &BinaryJoltBackend<F128, u128>,
    proving: &impl ProvingBackend,
) -> Result<Vec<u8>, BinaryJoltProverError> {
    let _prove = tracing::info_span!("rv64i.prove").entered();
    preprocessing
        .verifier()
        .admit_default_integer_route(statement, witness.trace_exponent()?)?;
    let WitnessTrace::Wide(packed) = &witness.trace else {
        return Err(BinaryJoltProverError::OutputLayoutMismatch);
    };
    let (checked, log_K_ram, trace, family) = admit_typed_with_records(
        preprocessing,
        statement,
        witness,
        packed,
        IntegerAdmission::Full,
        AdmissionRows::Supplied,
        None,
    )?;
    if checked.layout().configuration().xbigint() {
        return bigint::prove_fresh::<S, BinaryJoltTranscript, _, u128>(
            preprocessing,
            backend,
            proving,
            (checked, log_K_ram, trace, family),
            &preprocessing.registered_parameters()?,
            |_, _| Ok(()),
            |_| {},
        )
        .map(|(proof, _)| proof);
    }
    if checked.layout().configuration().m() {
        return execution::bridged::prove_integer_checked::<S, BinaryJoltTranscript, u128>(
            preprocessing,
            checked,
            witness,
            trace,
            family.as_ref().map(|family| (family, None)),
            backend,
            proving,
            &preprocessing.registered_parameters()?,
            |_| {},
        )
        .map(|(proof, _)| proof);
    }
    prove_typed::<S, BinaryJoltTranscript, u128>(
        preprocessing,
        checked,
        log_K_ram,
        trace,
        family,
        backend,
        proving,
        &preprocessing.registered_parameters()?,
        SourcePreparation::Cpu,
        |_| {},
    )
    .map(|(proof, _)| proof)
}
