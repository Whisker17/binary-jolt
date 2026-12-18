//! Prover calls on the bit-table commitment seam share packed rows by `Arc`.
use crate::prover::ProverPreprocessing;
use binary_jolt_arith::BitsRow;
use binary_jolt_pcs::commit::StaticProverState;
use binary_jolt_transcript::schedule::Output;
use binary_jolt_verifier::commitment::{
    BitsCommitmentScheme, BitsGeometry, BitsOpening, StaticGeometry, StaticOpening,
};
use binary_jolt_verifier::hash_suite::HashSuite;
use binary_jolt_verifier::preprocessing::VerifierPreprocessing;
use binary_jolt_verifier::transcript::PreparedTranscript;
use binary_jolt_verifier::whir::join::CommittedOpeningProof;
use binary_jolt_verifier::whir::params::{ParameterSet, TraceOpening};
use binary_jolt_verifier::whir::wire::{WhirCommitment, WhirOpeningProof};
use binary_jolt_verifier::whir::WhirBits;
use std::error::Error as StdError;
use std::sync::Arc;
use thiserror::Error;
#[cfg(any(test, feature = "test-utils"))]
pub mod transparent;
pub mod whir;

/// Prover half of the bit-table scheme, with commit absorption matching `verify_commit` and opening after column absorption.
/// Packed rows share their allocation; the codeword is a new buffer, with no packed copy of the rows.
pub trait BitsCommitmentProver: BitsCommitmentScheme {
    /// Immutable shared static commitment state, borrowed by the per-proof openings.
    type StaticProverState;
    /// Verifier setup used to replay the derived key's static transcript.
    fn verifier_setup(setup: &Self::ProverSetup) -> &Self::VerifierSetup;
    /// Commits the static rows using the static transcript, hashing under
    /// `suite`.
    fn commit_static<T: PreparedTranscript>(
        setup: &Self::ProverSetup,
        suite: HashSuite,
        geometry: StaticGeometry,
        rows: &Arc<Vec<BitsRow>>,
        transcript: &mut T,
    ) -> Result<(Self::StaticKey, Self::StaticProverState), Self::Error>;
    /// Opens the two static faces using immutable preprocessing shared across proofs.
    fn open_static<T: PreparedTranscript>(
        setup: &Self::ProverSetup,
        state: &Self::StaticProverState,
        opening: &StaticOpening<'_>,
        transcript: &mut T,
    ) -> Result<Self::StaticOpeningProof, Self::Error>;
    /// Scheme setup borrowed by both prover phases.
    type ProverSetup;
    /// Per-proof trace commitment options, independent of reusable static setup.
    type TraceParameters: Default;
    /// Parameter-set identity bound before any trace commitment messages.
    /// Schemes without selectable trace parameters use the baseline identity.
    fn transcript_parameter_set(_parameters: &Self::TraceParameters) -> u8 {
        1
    }
    /// Resolve a registered row when the caller did not request explicit trace options.
    fn registered_parameters(id: u8) -> Option<Self::TraceParameters> {
        let parameters = Self::TraceParameters::default();
        (Self::transcript_parameter_set(&parameters) == id).then_some(parameters)
    }
    /// State retained after commit and consumed by one opening operation.
    type ProverState;
    /// State a dispatched commit retains for [`Self::open_dispatched`]: the CPU
    /// state, or a device route's own, which carries its route until consumed.
    type DispatchState: From<Self::ProverState>;
    /// Releases regenerable host codeword storage while a continuation runs its native stages.
    fn defer_trace_codeword(state: Self::DispatchState) -> Self::DispatchState {
        state
    }
    /// Commits exactly `2^log_rows` packed rows and absorbs all scheme messages after the preamble, before front-end challenges.
    /// Returns the scheme's typed error for unsupported geometry or inconsistent rows, retaining shared rows for the opening phase.
    fn commit<T: PreparedTranscript>(
        setup: &Self::ProverSetup,
        suite: HashSuite,
        parameters: &Self::TraceParameters,
        geometry: BitsGeometry,
        trace_opening: TraceOpening,
        bits: &Arc<[BitsRow]>,
        transcript: &mut T,
    ) -> Result<(Self::Commitment, Self::ProverState), Self::Error>;
    /// [`Self::commit`] on the route `execution` selects. On the CPU it is that
    /// commit; a scheme without a device commit refuses a device route before
    /// any work, and only WHIR overrides this.
    #[expect(
        clippy::too_many_arguments,
        reason = "the arguments of `commit` plus the execution route"
    )]
    fn commit_dispatched<T: PreparedTranscript>(
        setup: &Self::ProverSetup,
        suite: HashSuite,
        parameters: &Self::TraceParameters,
        geometry: BitsGeometry,
        trace_opening: TraceOpening,
        bits: &Arc<[BitsRow]>,
        transcript: &mut T,
        execution: CommitExecution,
    ) -> Result<(Self::Commitment, Self::DispatchState), PcsDispatchError> {
        match execution {
            CommitExecution::Cpu => Self::commit(
                setup,
                suite,
                parameters,
                geometry,
                trace_opening,
                bits,
                transcript,
            )
            .map(|(commitment, state)| (commitment, state.into()))
            .map_err(|error| PcsDispatchError::Scheme(Box::new(error))),
        }
    }

    /// Consumes retained state to open at low-variable-first points, after all 256 columns are absorbed and the column point is drawn.
    /// Returns the scheme's typed error for inconsistent geometry, invalid request dimensions or an unsupported opening.
    fn open<T: PreparedTranscript>(
        setup: &Self::ProverSetup,
        state: Self::ProverState,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
    ) -> Result<Self::OpeningProof, Self::Error>;
    /// Opens the state [`Self::commit_dispatched`] returned, on the route that
    /// state carries; there is no selection at open.
    fn open_dispatched<T: PreparedTranscript>(
        setup: &Self::ProverSetup,
        state: Self::DispatchState,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
    ) -> Result<Self::OpeningProof, PcsDispatchError>;
    /// Opens a committed program and its trace using the public schedule selector.
    fn open_committed_dispatched<T: PreparedTranscript>(
        setup: &Self::ProverSetup,
        state: Self::DispatchState,
        static_state: &Self::StaticProverState,
        opening: &BitsOpening<'_>,
        statics: &StaticOpening<'_>,
        transcript: &mut T,
    ) -> Result<Self::CommittedOpeningProof, PcsDispatchError>;

    fn open_dispatched_stream<T: PreparedTranscript>(
        setup: &Self::ProverSetup,
        state: Self::DispatchState,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
        wire: &mut Output,
    ) -> Result<(), PcsDispatchError>;

    fn open_committed_dispatched_stream<T: PreparedTranscript>(
        setup: &Self::ProverSetup,
        state: Self::DispatchState,
        static_state: &Self::StaticProverState,
        opening: &BitsOpening<'_>,
        statics: &StaticOpening<'_>,
        transcript: &mut T,
        wire: &mut Output,
    ) -> Result<(), PcsDispatchError>;

    /// This scheme's types as the WHIR trace scheme's, for a device backend
    /// that runs its own WHIR commit and opening. Only WHIR returns them.
    fn whir() -> Option<WhirTypes<Self>> {
        None
    }

    /// Clones a committed verifier view with an independent shape-plan cache
    /// for off-thread cut-budget probes. Only WHIR implements this.
    fn probe_verifier(
        _verifier: &VerifierPreprocessing<Self>,
    ) -> Option<VerifierPreprocessing<WhirBits>>
    where
        Self: Sized,
    {
        None
    }

    /// Borrows this [`ProverPreprocessing`] as [`WhirBits`] when `Self` is
    /// [`WhirBits`], allowing scoped chunk-0 overlap to run admission off the
    /// calling thread without extra `Sync` bounds on generic schemes.
    fn whir_preprocessing(
        _preprocessing: &ProverPreprocessing<Self>,
    ) -> Option<&ProverPreprocessing<WhirBits>>
    where
        Self: Sized,
    {
        None
    }
}

/// The identity of a scheme's trace types with WHIR's, as conversions.
pub struct WhirTypes<S: BitsCommitmentProver + ?Sized> {
    pub parameters: fn(&S::TraceParameters) -> ParameterSet,
    pub commitment: fn(WhirCommitment) -> S::Commitment,
    pub opening: fn(WhirOpeningProof) -> S::OpeningProof,
    pub committed: fn(CommittedOpeningProof) -> S::CommittedOpeningProof,
    pub static_state: fn(&S::StaticProverState) -> &StaticProverState,
}

/// Where one proof's trace commit runs, selected for that proof alone.
pub enum CommitExecution {
    Cpu,
}

/// Why [`BitsCommitmentProver::commit_dispatched`] or
/// [`BitsCommitmentProver::open_dispatched`] failed.
#[derive(Debug, Error)]
pub enum PcsDispatchError {
    /// The scheme's own commit or opening failed.
    #[error("commitment scheme failed")]
    Scheme(#[source] Box<dyn StdError + Send + Sync>),
    /// The scheme has no device commit.
    #[error("the commitment scheme has no device commit")]
    UnsupportedScheme,
    /// The backend kept the trace oracle on its device and did not open it.
    #[error("the trace oracle is device-resident and the backend did not open it")]
    DeviceOracle,
    /// The resident trace commit lacked a valid device lease or backend support.
    #[error("the proving backend has no valid resident trace lease for commit")]
    MissingResidentLease,
}
