//! CPU proving half of the full-proof WHIR test adapters.

use super::{BitsCommitmentProver, PcsDispatchError};
use binary_jolt_arith::BitsRow;
use binary_jolt_pcs::{
    backend::CommitPlan,
    commit::{commit_with_plan, ProverState, StaticProverState},
    open,
};
use binary_jolt_transcript::schedule::Output;
use binary_jolt_verifier::transcript::PreparedTranscript;
use binary_jolt_verifier::{
    commitment::{BitsGeometry, BitsOpening, StaticGeometry, StaticOpening},
    hash_suite::HashSuite,
    whir::{
        error::WhirError,
        join::CommittedOpeningProof,
        params::{ParameterSet, TraceOpening},
        test_utils::SelectedWhirBits,
        wire::{StaticOpeningProof, WhirCommitment, WhirOpeningProof},
        WhirBits,
    },
};
use std::sync::Arc;

/// Retains the public parameter set used to select the test opening format.
pub struct SelectedWhirProverState {
    parameters: ParameterSet,
    state: ProverState,
}

impl<const JOIN: bool, const LOW_GRIND: bool> BitsCommitmentProver
    for SelectedWhirBits<JOIN, LOW_GRIND>
{
    type ProverSetup = ();
    type TraceParameters = ParameterSet;

    fn transcript_parameter_set(parameters: &ParameterSet) -> u8 {
        parameters.id()
    }

    fn registered_parameters(id: u8) -> Option<ParameterSet> {
        WhirBits::registered_parameters(id)
    }

    type ProverState = SelectedWhirProverState;
    type DispatchState = SelectedWhirProverState;
    type StaticProverState = StaticProverState;

    fn verifier_setup(setup: &()) -> &() {
        setup
    }

    fn commit_static<T: PreparedTranscript>(
        setup: &(),
        suite: HashSuite,
        geometry: StaticGeometry,
        rows: &Arc<Vec<BitsRow>>,
        transcript: &mut T,
    ) -> Result<(WhirCommitment, StaticProverState), WhirError> {
        WhirBits::commit_static(setup, suite, geometry, rows, transcript)
    }

    fn open_static<T: PreparedTranscript>(
        setup: &(),
        state: &StaticProverState,
        opening: &StaticOpening<'_>,
        transcript: &mut T,
    ) -> Result<StaticOpeningProof, WhirError> {
        WhirBits::open_static(setup, state, opening, transcript)
    }

    fn commit<T: PreparedTranscript>(
        setup: &(),
        suite: HashSuite,
        parameters: &ParameterSet,
        geometry: BitsGeometry,
        trace_opening: TraceOpening,
        bits: &Arc<[BitsRow]>,
        transcript: &mut T,
    ) -> Result<(WhirCommitment, SelectedWhirProverState), WhirError> {
        let committed = if LOW_GRIND {
            let schedule = Self::trace_schedule(geometry, *parameters, trace_opening)?;
            commit_with_plan(
                CommitPlan::with_schedule(geometry, schedule)?.with_hash_suite(suite),
                bits,
                transcript,
            )
        } else {
            WhirBits::commit(
                setup,
                suite,
                parameters,
                geometry,
                trace_opening,
                bits,
                transcript,
            )
        };
        committed.map(|(commitment, state)| {
            (
                commitment,
                SelectedWhirProverState {
                    parameters: *parameters,
                    state,
                },
            )
        })
    }

    fn open<T: PreparedTranscript>(
        setup: &(),
        state: SelectedWhirProverState,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
    ) -> Result<WhirOpeningProof, WhirError> {
        WhirBits::open(setup, state.state, opening, transcript)
    }

    fn open_dispatched<T: PreparedTranscript>(
        setup: &(),
        state: SelectedWhirProverState,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
    ) -> Result<WhirOpeningProof, PcsDispatchError> {
        Self::open(setup, state, opening, transcript)
            .map_err(|error| PcsDispatchError::Scheme(Box::new(error)))
    }

    fn open_dispatched_stream<T: PreparedTranscript>(
        (): &(),
        state: Self::DispatchState,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
        wire: &mut Output,
    ) -> Result<(), PcsDispatchError> {
        open::open_stream(state.state, opening, transcript, wire)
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
        let selection = Self::selection(opening.geometry, statics.geometry, state.parameters)
            .map_err(|error| PcsDispatchError::Scheme(Box::new(error)))?;
        let schedule = LOW_GRIND
            .then(|| Self::static_schedule(statics.geometry))
            .transpose()
            .map_err(|error| PcsDispatchError::Scheme(Box::new(error)))?;
        open::open_committed_selected_stream(
            state.state,
            static_state,
            opening,
            statics,
            (schedule, selection),
            transcript,
            wire,
        )
        .map_err(|error| PcsDispatchError::Scheme(Box::new(error)))
    }
    fn defer_trace_codeword(mut state: Self::DispatchState) -> Self::DispatchState {
        if LOW_GRIND {
            state.state.defer_codeword();
        }
        state
    }

    fn open_committed_dispatched<T: PreparedTranscript>(
        (): &(),
        state: SelectedWhirProverState,
        static_state: &StaticProverState,
        opening: &BitsOpening<'_>,
        statics: &StaticOpening<'_>,
        transcript: &mut T,
    ) -> Result<CommittedOpeningProof, PcsDispatchError> {
        let selection = Self::selection(opening.geometry, statics.geometry, state.parameters)
            .map_err(|error| PcsDispatchError::Scheme(Box::new(error)))?;
        if LOW_GRIND {
            let static_schedule = Self::static_schedule(statics.geometry)
                .map_err(|error| PcsDispatchError::Scheme(Box::new(error)))?;
            return open::open_committed_with_schedules(
                state.state,
                static_state,
                opening,
                statics,
                (static_schedule, selection),
                transcript,
            )
            .map_err(|error| PcsDispatchError::Scheme(Box::new(error)));
        }
        open::open_committed_with_selection(
            state.state,
            static_state,
            opening,
            statics,
            selection,
            transcript,
        )
        .map_err(|error| PcsDispatchError::Scheme(Box::new(error)))
    }
}
