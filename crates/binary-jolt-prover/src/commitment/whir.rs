//! Production bit-table commitment adapter using the shared WHIR prover.

use super::{BitsCommitmentProver, CommitExecution, PcsDispatchError, WhirTypes};
use crate::prover::ProverPreprocessing;
use binary_jolt_arith::BitsRow;
use binary_jolt_pcs::{
    backend::CommitPlan,
    commit::{self, ProverState, StaticProverState},
    open,
};
use binary_jolt_transcript::schedule::Output;
use binary_jolt_verifier::transcript::PreparedTranscript;
use binary_jolt_verifier::{
    commitment::{BitsGeometry, BitsOpening, StaticGeometry, StaticOpening},
    hash_suite::HashSuite,
    preprocessing::VerifierPreprocessing,
    whir::{
        error::WhirError,
        join::CommittedOpeningProof,
        params::{ParameterSet, TraceOpening},
        wire::{StaticOpeningProof, WhirCommitment, WhirOpeningProof},
        WhirBits,
    },
};
use std::sync::Arc;

#[cfg(feature = "test-utils")]
#[path = "selected.rs"]
mod selected;

/// A dispatched WHIR commit's state. A host state may defer its codeword.
/// A device state holds its level-zero oracle until opening.
pub enum WhirDispatchState {
    Host(ProverState),
}

impl From<ProverState> for WhirDispatchState {
    fn from(state: ProverState) -> Self {
        Self::Host(state)
    }
}

impl BitsCommitmentProver for WhirBits {
    type ProverSetup = ();
    type TraceParameters = ParameterSet;

    fn transcript_parameter_set(parameters: &ParameterSet) -> u8 {
        parameters.id()
    }

    fn registered_parameters(id: u8) -> Option<ParameterSet> {
        ParameterSet::trace(id).ok()
    }

    type ProverState = ProverState;
    type DispatchState = WhirDispatchState;
    type StaticProverState = StaticProverState;

    fn defer_trace_codeword(mut state: Self::DispatchState) -> Self::DispatchState {
        match &mut state {
            WhirDispatchState::Host(state) => state.defer_codeword(),
        }
        state
    }

    fn open_committed_dispatched<T: PreparedTranscript>(
        (): &(),
        state: WhirDispatchState,
        static_state: &StaticProverState,
        opening: &BitsOpening<'_>,
        statics: &StaticOpening<'_>,
        transcript: &mut T,
    ) -> Result<CommittedOpeningProof, PcsDispatchError> {
        match state {
            WhirDispatchState::Host(state) => {
                open::open_committed(state, static_state, opening, statics, transcript)
                    .map_err(|error| PcsDispatchError::Scheme(Box::new(error)))
            }
        }
    }

    fn open_dispatched_stream<T: PreparedTranscript>(
        (): &(),
        state: Self::DispatchState,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
        wire: &mut Output,
    ) -> Result<(), PcsDispatchError> {
        let WhirDispatchState::Host(state) = state;
        open::open_stream(state, opening, transcript, wire)
            .map_err(|error| PcsDispatchError::Scheme(Box::new(error)))
    }

    fn open_committed_dispatched_stream<T: PreparedTranscript>(
        (): &(),
        state: Self::DispatchState,
        static_state: &Self::StaticProverState,
        opening: &BitsOpening<'_>,
        statics: &StaticOpening<'_>,
        transcript: &mut T,
        wire: &mut Output,
    ) -> Result<(), PcsDispatchError> {
        let WhirDispatchState::Host(state) = state;
        open::open_committed_stream(state, static_state, opening, statics, transcript, wire)
            .map_err(|error| PcsDispatchError::Scheme(Box::new(error)))
    }
    fn whir() -> Option<WhirTypes<Self>> {
        fn same<T>(value: &T) -> &T {
            value
        }
        Some(WhirTypes {
            parameters: |parameters| *parameters,
            commitment: |commitment| commitment,
            opening: |opening| opening,
            committed: |committed| committed,
            static_state: same,
        })
    }

    fn probe_verifier(
        verifier: &VerifierPreprocessing<Self>,
    ) -> Option<VerifierPreprocessing<WhirBits>> {
        let key = verifier.key()?;
        let row = verifier.registration().ok()??;
        if row.is_advised_single() {
            return None;
        }
        Some(VerifierPreprocessing::committed(
            Arc::clone(key),
            (),
            verifier.admission(),
        ))
    }

    fn whir_preprocessing(
        preprocessing: &ProverPreprocessing<Self>,
    ) -> Option<&ProverPreprocessing<WhirBits>> {
        Some(preprocessing)
    }

    fn verifier_setup(setup: &()) -> &() {
        setup
    }

    fn commit_static<T: PreparedTranscript>(
        (): &(),
        suite: HashSuite,
        geometry: StaticGeometry,
        rows: &Arc<Vec<BitsRow>>,
        transcript: &mut T,
    ) -> Result<(WhirCommitment, Self::StaticProverState), WhirError> {
        commit::commit_static_with_suite(suite, geometry, rows, transcript)
    }

    fn open_static<T: PreparedTranscript>(
        (): &(),
        state: &Self::StaticProverState,
        opening: &StaticOpening<'_>,
        transcript: &mut T,
    ) -> Result<StaticOpeningProof, WhirError> {
        open::open_static(state, opening, transcript)
    }

    fn commit<T: PreparedTranscript>(
        (): &(),
        suite: HashSuite,
        parameters: &ParameterSet,
        geometry: BitsGeometry,
        trace_opening: TraceOpening,
        bits: &Arc<[BitsRow]>,
        transcript: &mut T,
    ) -> Result<(WhirCommitment, ProverState), WhirError> {
        let plan = CommitPlan::trace(geometry, *parameters, trace_opening)?.with_hash_suite(suite);
        commit::commit_with_plan(plan, bits, transcript)
    }

    fn commit_dispatched<T: PreparedTranscript>(
        (): &(),
        suite: HashSuite,
        parameters: &ParameterSet,
        geometry: BitsGeometry,
        trace_opening: TraceOpening,
        bits: &Arc<[BitsRow]>,
        transcript: &mut T,
        execution: CommitExecution,
    ) -> Result<(WhirCommitment, WhirDispatchState), PcsDispatchError> {
        match execution {
            CommitExecution::Cpu => Self::commit(
                &(),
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

    fn open<T: PreparedTranscript>(
        (): &(),
        state: ProverState,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
    ) -> Result<WhirOpeningProof, WhirError> {
        open::open(state, opening, transcript)
    }

    fn open_dispatched<T: PreparedTranscript>(
        (): &(),
        state: WhirDispatchState,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
    ) -> Result<WhirOpeningProof, PcsDispatchError> {
        match state {
            WhirDispatchState::Host(state) => open::open(state, opening, transcript)
                .map_err(|error| PcsDispatchError::Scheme(Box::new(error))),
        }
    }
}
