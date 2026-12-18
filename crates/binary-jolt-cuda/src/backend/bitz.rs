//! The folded native integer path and its CPU capability boundary.

pub(super) mod native;
mod partials;
#[cfg_attr(
    not(feature = "cuda"),
    expect(dead_code, reason = "host planning uses the table declarations")
)]
mod piop;
pub(super) use piop::resident_fault;
pub use piop::ResidentFault;
#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
pub(super) mod shared;
mod strict;
#[cfg_attr(
    not(feature = "cuda"),
    expect(dead_code, reason = "host planning uses the table declarations")
)]
pub(crate) mod tree;

#[cfg(test)]
mod tests;

#[cfg(feature = "cuda")]
use binary_jolt_prover::bitz::front::IntegerRun;
use binary_jolt_prover::error::BinaryJoltProverError;
#[cfg(feature = "cuda")]
use binary_jolt_prover::prover::backend::BitzInput;
#[cfg(feature = "cuda")]
use binary_jolt_prover::prover::{CpuBackend, ProvingBackend};
#[cfg(feature = "cuda")]
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
#[cfg(feature = "cuda")]
use binary_jolt_verifier::statement::CheckedInputs;
#[cfg(feature = "cuda")]
use binary_jolt_verifier::transcript::PreparedTranscript;
use std::sync::atomic::Ordering;
#[cfg(feature = "cuda")]
use std::sync::PoisonError;

use super::CudaSession;
#[cfg(feature = "cuda")]
use super::WireOutput;

use crate::device::{schedule::ScheduleError, GpuError, PlanError, Refusal};
use binary_jolt_verifier::bitz::exponent::BitzError as ExponentError;
use std::error::Error;

pub(crate) use native::BitzLayouts;
use native::MissingPlacement;
pub(crate) use strict::{check_whir_close, AdmittedArithmetic};
pub(in crate::backend) use strict::{
    finish_strict_bigint_slot, invalidate_strict_bigint_slot, ResidentBigintPayloads,
    StrictBigintState, StrictDispatch,
};
pub(crate) use tree::{AbsenceReceipt, BridgeExit, Front, JointPlan, RegistrationReceipt};

#[derive(Debug, thiserror::Error)]
pub enum BitzError {
    #[error("resident BitZ fault {0:?}")]
    Resident(ResidentFault),
    #[error("the shape already declares an integer proof")]
    Declared,
    #[error("the BitZ inputs disagree with the admitted integer layout")]
    Shape,
    #[error("the BitZ layer receipt disagrees with its schedule")]
    ScheduleReceipt,
    #[error(transparent)]
    Device(Box<dyn Error + Send + Sync>),
    #[error(transparent)]
    Gpu(#[from] GpuError),
    #[error(transparent)]
    Plan(#[from] PlanError),
    #[error(transparent)]
    Capacity(#[from] Refusal),
    #[error(transparent)]
    Schedule(#[from] ScheduleError),
    #[error(transparent)]
    Exponent(#[from] ExponentError),
}

fn device_error(error: impl Error + Send + Sync + 'static) -> BitzError {
    BitzError::Device(Box::new(error))
}

// A host bigint witness cannot establish the replay binding, even when the
// statement has no M records and the session declares no auxiliary slots.
pub(super) fn check_placement(
    strict: bool,
    live_bigint: bool,
    bigint_input: bool,
) -> Result<(), BinaryJoltProverError> {
    if strict && (live_bigint || bigint_input) {
        crate::device::telemetry::decline("bitz.missing_placement", true);
        return Err(BinaryJoltProverError::Device(Box::new(MissingPlacement)));
    }
    Ok(())
}

// keep: (e) X-only input cannot bypass the strict guard via either representation.
#[test]
fn strict_bigint_requires_placement() {
    use super::observe_batch;
    use crate::device::telemetry::{Outcome, Stage};
    use crate::device::DeviceTelemetry;

    for (live, input) in [(true, false), (false, true), (true, true)] {
        let (result, events) = observe_batch(Stage::Bitz, || check_placement(true, live, input));
        assert_eq!(events.len(), 1);
        assert_eq!(
            events[0].outcome,
            Outcome::Refused("bitz.missing_placement")
        );
        assert_eq!(events[0].traffic, DeviceTelemetry::default());
        assert!(matches!(
            result,
            Err(BinaryJoltProverError::Device(error)) if error.is::<MissingPlacement>()
        ));
        assert!(check_placement(false, live, input).is_ok());
    }
    assert!(check_placement(true, false, false).is_ok());
}

impl CudaSession<'_> {
    /// The number of integer arithmetic proofs completed on the device.
    pub fn bitz_runs(&self) -> usize {
        self.bitz_runs.load(Ordering::Relaxed)
    }

    #[cfg(feature = "cuda")]
    pub(super) fn prove_integer<S: BitsCommitmentScheme, T: PreparedTranscript>(
        &self,
        checked: &CheckedInputs<'_, S>,
        admitted: &AdmittedArithmetic<'_>,
        input: BitzInput<'_>,
        transcript: &mut T,
        wire: &mut WireOutput,
    ) -> Result<IntegerRun, BinaryJoltProverError> {
        if let BitzInput::Prepared(slot) = &input {
            if let Some(driver) = self.native_integer(checked, slot, transcript)? {
                use crate::device::telemetry::{self, Phase};
                telemetry::phase(Phase::Preparation);
                let result = if self.shape.requires_device() {
                    let mut expanded = self.expanded.lock().unwrap_or_else(PoisonError::into_inner);
                    let trace = expanded.as_mut().ok_or_else(|| {
                        telemetry::decline("bitz.missing_expansion", true);
                        BinaryJoltProverError::Device(Box::new(BitzError::Shape))
                    })?;
                    let result = driver.prove(slot, Some(trace), transcript, wire);
                    if result.is_err() {
                        drop(expanded.take());
                    }
                    result?
                } else {
                    driver.prove(slot, None, transcript, wire)?
                };
                let _ = self.bitz_runs.fetch_add(1, Ordering::Relaxed);
                self.note_front_completion();
                if !checked.families().has_bigint_records() {
                    self.note_bridge_absent();
                }
                return Ok(result);
            }
        }
        if admitted.has_live_arithmetic() {
            self.allow_host("bitz.arithmetic")?;
        }
        if self.shape.bitz_layouts_for(checked.families()).is_some() {
            return Err(BinaryJoltProverError::Device(Box::new(BitzError::Shape)));
        }
        CpuBackend.prove_bitz_stream(checked, input, transcript, wire)
    }
}

// keep: (e) A direct strict bigint call without ingress must refuse before host dispatch.
#[cfg(all(test, not(feature = "cuda")))]
#[test]
fn strict_session_refuses_unbound_bigint() -> Result<(), Box<dyn Error>> {
    use super::outer::tests::rv64i_shape;
    use crate::CudaBackend;
    use binary_jolt_arith::Configuration;
    use binary_jolt_prover::prover::{backend::BitzInput, ProvingBackend};
    use binary_jolt_prover::test_programs::{program_words_fixture_with_facts, Program};
    use binary_jolt_verifier::program::ProgramMode;
    use binary_jolt_verifier::statement::CheckedInputs;
    use binary_jolt_verifier::transcript::BinaryJoltTranscript;

    let program = Program::CountingLoop;
    let (statement, prep, witness, _) = program_words_fixture_with_facts(
        program,
        7,
        program.words(),
        3,
        ProgramMode::Committed,
        Configuration::RV64I,
    );
    let checked = CheckedInputs::of_statement(
        &prep,
        &statement,
        witness.trace_exponent()?,
        u8::try_from(witness.layout().log_K_ram())?,
        witness.final_pc(),
    )?;
    let shape = rv64i_shape(&prep, &checked);
    let backend = CudaBackend::emulated(&shape)?;
    let session = backend.session(&shape)?;
    let mut transcript = BinaryJoltTranscript::new_with_seed(&[0; 32].into(), &0_u64, [0; 32]);
    let result = session.prove_bitz(
        &checked,
        BitzInput::Bigint {
            rows: &[],
            witness: &witness,
        },
        &mut transcript,
    );
    assert!(
        matches!(result, Err(BinaryJoltProverError::Device(error)) if error.is::<MissingPlacement>())
    );
    assert_eq!(session.bitz_runs(), 0);
    Ok(())
}
