pub(super) mod stream;
use crate::advice::{AdviceError, AdvisedExecutionBinding, CheckedAdvisedExecution};
use crate::commitment::{BitsCommitmentScheme, BitsGeometry};
use crate::error::BinaryJoltVerifierError;
use crate::statement::{check_row_exponent, CheckedInputs};
use crate::transcript::SessionTranscript;
use crate::whir::WhirVerifierState;
#[cfg(not(target_os = "zkvm"))]
use crate::{
    bitz::{
        plan::{BitzVersion, PrimeSource},
        prime,
    },
    preprocessing::VerifierPreprocessing,
    proof::Header,
    statement::Statement,
    transcript::BinaryJoltVerifierTranscript,
};
#[cfg(all(test, feature = "test-utils"))]
use crate::{commitment::BitsWire, whir::WhirBits};

fn commitment_geometry<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
) -> Result<usize, BinaryJoltVerifierError> {
    let family = checked.families().has_bigint_classes()
        || checked.families().first_present().is_some()
        || checked.families().integer_placement().is_some();
    let log_rows = if family {
        checked.log_T() + checked.families().placement().log_committed_sheets()
    } else {
        check_row_exponent(checked.log_T(), checked.layout())?
    };
    Ok(log_rows)
}

#[cfg(all(test, feature = "test-utils"))]
#[expect(clippy::unwrap_used, reason = "checked catalogue commitment fixtures")]
pub(crate) fn fixture_trace_commitment<T: SessionTranscript>(
    checked: &CheckedInputs<'_, WhirBits>,
    common: Option<&CheckedAdvisedExecution>,
) -> (T, WhirVerifierState) {
    use crate::whir::{
        params::{ParameterSet, TraceContext},
        wire::WhirCommitment,
    };
    use jolt_field::{Zero, F128};

    let log_rows = commitment_geometry(checked).unwrap();
    let parameters = ParameterSet::default();
    let context = TraceContext::for_opening(
        BitsGeometry { log_rows },
        parameters,
        checked.trace_opening(),
    )
    .unwrap();
    let commitment = WhirCommitment {
        parameters,
        root: [0x41; 32],
        samples: vec![F128::zero(); context.into_schedule().commit_samples()],
    };
    let trace = bind_trace(
        checked,
        commitment.transcript_parameter_set(),
        common.map(CheckedAdvisedExecution::binding),
        common,
        log_rows,
        || Ok(commitment),
    )
    .unwrap();
    (trace.transcript, trace.state)
}

struct TraceCommitment<T, V> {
    transcript: T,
    state: V,
    advice_state: Option<WhirVerifierState>,
}

fn bind_trace<S: BitsCommitmentScheme, T: SessionTranscript>(
    checked: &CheckedInputs<'_, S>,
    set: u8,
    advice: Option<AdvisedExecutionBinding<'_>>,
    common: Option<&CheckedAdvisedExecution>,
    log_rows: usize,
    read: impl FnOnce() -> Result<S::Commitment, BinaryJoltVerifierError>,
) -> Result<TraceCommitment<T, S::VerifierState>, BinaryJoltVerifierError> {
    let preprocessing = checked.preprocessing();
    let mut transcript = crate::bitz::placement::commit_preamble::<S, T>(checked, set)?;
    let advice_state = if let Some(binding) = advice {
        let row = checked
            .admitted_registration()
            .ok_or(AdviceError::Admission)?;
        let single;
        let common = if let Some(common) = common {
            common
        } else {
            single = CheckedAdvisedExecution::new(
                checked,
                row,
                binding.n_max,
                set,
                binding.identity.clone(),
                false,
            )?;
            &single
        };
        common.bind_chunk_with_registration(checked, set, binding, &mut transcript, row)?;
        if checked.role().has_input() {
            None
        } else {
            Some(binding.identity.verifier_state::<T>()?)
        }
    } else {
        None
    };
    let commitment = read()?;
    let state = S::verify_commit(
        preprocessing.scheme(),
        preprocessing.hash_suite(),
        BitsGeometry { log_rows },
        checked.trace_opening(),
        &commitment,
        &mut transcript,
    )
    .map_err(|error| BinaryJoltVerifierError::CommitPhase(Box::new(error)))?;
    Ok(TraceCommitment {
        transcript,
        state,
        advice_state,
    })
}

/// Collect the host prime certificate directly from the admitted prefix.
/// The receiving verifier independently checks the entire proof.
#[cfg(not(target_os = "zkvm"))]
pub fn record_stream_prime<S: BitsCommitmentScheme>(
    bytes: &[u8],
    preprocessing: &VerifierPreprocessing<S>,
    statement: &Statement,
    common: Option<&CheckedAdvisedExecution>,
) -> Result<(), BinaryJoltVerifierError> {
    use crate::advice::AdvicePolicy;
    let (header, checked) = crate::proof::admit(
        bytes,
        preprocessing,
        statement,
        AdvicePolicy::Require,
        common,
    )?;
    record_admitted_prime(&header, &checked, common)
}

#[cfg(not(target_os = "zkvm"))]
pub(super) fn record_admitted_prime<S: BitsCommitmentScheme>(
    header: &Header<'_>,
    checked: &CheckedInputs<'_, S>,
    common: Option<&CheckedAdvisedExecution>,
) -> Result<(), BinaryJoltVerifierError> {
    let (plan, version) = if checked.layout().configuration().xbigint() {
        (checked.bigint_plan(), &BitzVersion::XBIGINT)
    } else if checked.layout().configuration().m() {
        let prepared = checked.prepared_integer()?;
        (prepared.plan(), prepared.version())
    } else {
        return Ok(());
    };
    let Some(plan) = plan else { return Ok(()) };
    if matches!(plan.schedule.prime, PrimeSource::Fixed { .. }) {
        return Ok(());
    }
    let log_rows = commitment_geometry(checked)?;
    let set = header.parameter_set();
    let mut stream = header.stream();
    let mut trace = bind_trace::<S, BinaryJoltVerifierTranscript<'static>>(
        checked,
        set,
        header.advice(),
        common,
        log_rows,
        || {
            S::read_stream_commitment(
                &mut stream,
                BitsGeometry { log_rows },
                checked.trace_opening(),
                set,
            )
        },
    )?;
    let _prime = prime::verify_stream(&mut trace.transcript, &plan.schedule, version, &mut stream)?;
    Ok(())
}
