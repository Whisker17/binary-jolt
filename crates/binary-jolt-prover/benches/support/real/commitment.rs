use binary_jolt_arith::{BitsRow, Configuration};
use binary_jolt_prover::commitment::{BitsCommitmentProver, PcsDispatchError};
use binary_jolt_transcript::schedule::Output;
use binary_jolt_verifier::admission::wire_bound::BackendWireBound;
use binary_jolt_verifier::commitment::{
    BitsCommitmentScheme, BitsGeometry, BitsOpening, CommittedInput, OpeningRequest,
};
use binary_jolt_verifier::commitment::{StaticGeometry, StaticOpening};
use binary_jolt_verifier::error::{BinaryJoltVerifierError, ProofDecodeError};
use binary_jolt_verifier::hash_suite::HashSuite;
use binary_jolt_verifier::proof::stream::Stream;
use binary_jolt_verifier::transcript::PreparedTranscript;
use binary_jolt_verifier::whir::{merkle::MerkleScratch, params::TraceOpening};
use jolt_field::F128;
use jolt_transcript::FieldTranscript;
use std::{
    marker::PhantomData,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

pub type Clock = Arc<Mutex<[Duration; 2]>>;
pub struct Timed<S>(PhantomData<S>);
impl<S: BitsCommitmentScheme> BitsCommitmentScheme for Timed<S> {
    const BACKEND_ID: Option<u16> = S::BACKEND_ID;

    fn read_stream_commitment(
        stream: &mut Stream<'_>,
        geometry: BitsGeometry,
        opening: TraceOpening,
        parameter_set: u8,
    ) -> Result<Self::Commitment, BinaryJoltVerifierError> {
        S::read_stream_commitment(stream, geometry, opening, parameter_set)
    }

    fn verify_trace_stream<T: FieldTranscript<F128>>(
        setup: &Self::VerifierSetup,
        state: Self::VerifierState,
        static_state: Option<&Self::StaticState>,
        request: &OpeningRequest<'_>,
        stream: &mut Stream<'_>,
        session: (&mut T, &mut MerkleScratch),
    ) -> Result<(), BinaryJoltVerifierError> {
        S::verify_trace_stream(setup, state, static_state, request, stream, session)
    }

    fn planned_backend_bound(
        geometry: BitsGeometry,
        statics: Option<StaticGeometry>,
        configuration: Configuration,
        commitment: &Self::Commitment,
    ) -> Result<Option<BackendWireBound>, ProofDecodeError> {
        S::planned_backend_bound(geometry, statics, configuration, commitment)
    }

    fn trace_backend_bound(
        geometry: BitsGeometry,
        statics: Option<StaticGeometry>,
        configuration: Configuration,
        parameter_set: u8,
    ) -> Result<Option<BackendWireBound>, ProofDecodeError> {
        S::trace_backend_bound(geometry, statics, configuration, parameter_set)
    }

    fn preparse_planned_backend(
        commitment: &[u8],
        opening: &[u8],
        geometry: BitsGeometry,
        trace_opening: TraceOpening,
        configuration: Configuration,
    ) -> Result<Option<BackendWireBound>, ProofDecodeError> {
        S::preparse_planned_backend(commitment, opening, geometry, trace_opening, configuration)
    }

    type CommittedOpeningProof = S::CommittedOpeningProof;
    fn write_committed_opening(
        proof: &Self::CommittedOpeningProof,
        out: &mut Vec<u8>,
        geometry: BitsGeometry,
        static_geometry: StaticGeometry,
        configuration: Configuration,
        commitment: &Self::Commitment,
    ) -> Result<(), Self::Error> {
        S::write_committed_opening(
            proof,
            out,
            geometry,
            static_geometry,
            configuration,
            commitment,
        )
    }
    fn read_committed_opening(
        bytes: &[u8],
        geometry: BitsGeometry,
        static_geometry: StaticGeometry,
        configuration: Configuration,
        commitment: &Self::Commitment,
    ) -> Option<Self::CommittedOpeningProof> {
        S::read_committed_opening(bytes, geometry, static_geometry, configuration, commitment)
    }
    fn verify_committed_opening<T: FieldTranscript<F128>>(
        setup: &Self::VerifierSetup,
        state: Self::VerifierState,
        static_state: &Self::StaticState,
        opening: &BitsOpening<'_>,
        statics: &StaticOpening<'_>,
        proof: CommittedInput<'_, Self>,
        transcript: &mut T,
    ) -> Option<Result<(), Self::Error>> {
        let CommittedInput::Owned(proof) = proof else {
            return None;
        };
        S::verify_committed_opening(
            setup,
            state,
            static_state,
            opening,
            statics,
            CommittedInput::Owned(proof),
            transcript,
        )
    }
    type StaticKey = S::StaticKey;
    type StaticState = S::StaticState;
    type StaticOpeningProof = <S as BitsCommitmentScheme>::StaticOpeningProof;
    fn verify_static_commit<T: FieldTranscript<F128>>(
        setup: &Self::VerifierSetup,
        suite: HashSuite,
        geometry: StaticGeometry,
        key: &Self::StaticKey,
        transcript: &mut T,
    ) -> Result<Self::StaticState, Self::Error> {
        S::verify_static_commit(setup, suite, geometry, key, transcript)
    }

    fn read_opening(
        bytes: &[u8],
        geometry: BitsGeometry,
        opening: TraceOpening,
        commitment: &Self::Commitment,
    ) -> Option<Self::OpeningProof> {
        S::read_opening(bytes, geometry, opening, commitment)
    }

    fn read_commitment(
        bytes: &[u8],
        geometry: BitsGeometry,
        trace_opening: TraceOpening,
    ) -> Option<Self::Commitment> {
        S::read_commitment(bytes, geometry, trace_opening)
    }

    type VerifierSetup = S::VerifierSetup;
    type Commitment = S::Commitment;
    type VerifierState = S::VerifierState;
    type OpeningProof = S::OpeningProof;
    type Error = S::Error;
    fn verify_commit<T: FieldTranscript<F128>>(
        setup: &Self::VerifierSetup,
        suite: HashSuite,
        geometry: BitsGeometry,
        trace_opening: TraceOpening,
        commitment: &Self::Commitment,
        transcript: &mut T,
    ) -> Result<Self::VerifierState, Self::Error> {
        S::verify_commit(
            setup,
            suite,
            geometry,
            trace_opening,
            commitment,
            transcript,
        )
    }
    fn verify_opening<T: FieldTranscript<F128>>(
        setup: &Self::VerifierSetup,
        state: Self::VerifierState,
        opening: &BitsOpening<'_>,
        proof: &Self::OpeningProof,
        transcript: &mut T,
    ) -> Result<(), Self::Error> {
        S::verify_opening(setup, state, opening, proof, transcript)
    }
}
impl<S: BitsCommitmentProver> BitsCommitmentProver for Timed<S> {
    #[expect(
        clippy::unwrap_used,
        reason = "a poisoned measurement mutex means the benchmark panicked"
    )]
    fn open_committed_dispatched<T: PreparedTranscript>(
        setup: &Self::ProverSetup,
        state: Self::DispatchState,
        static_state: &Self::StaticProverState,
        opening: &BitsOpening<'_>,
        statics: &StaticOpening<'_>,
        transcript: &mut T,
    ) -> Result<Self::CommittedOpeningProof, PcsDispatchError> {
        let start = Instant::now();
        let result = S::open_committed_dispatched(
            &setup.0,
            state.0.into(),
            static_state,
            opening,
            statics,
            transcript,
        );
        state.1.lock().unwrap()[1] += start.elapsed();
        result
    }

    #[expect(
        clippy::unwrap_used,
        reason = "a poisoned measurement mutex means the benchmark panicked"
    )]
    fn open_dispatched_stream<T: PreparedTranscript>(
        setup: &Self::ProverSetup,
        state: Self::DispatchState,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
        wire: &mut Output,
    ) -> Result<(), PcsDispatchError> {
        let start = Instant::now();
        let result = S::open_dispatched_stream(&setup.0, state.0.into(), opening, transcript, wire);
        state.1.lock().unwrap()[1] += start.elapsed();
        result
    }

    #[expect(
        clippy::unwrap_used,
        reason = "a poisoned measurement mutex means the benchmark panicked"
    )]
    fn open_committed_dispatched_stream<T: PreparedTranscript>(
        setup: &Self::ProverSetup,
        state: Self::DispatchState,
        static_state: &Self::StaticProverState,
        opening: &BitsOpening<'_>,
        statics: &StaticOpening<'_>,
        transcript: &mut T,
        wire: &mut Output,
    ) -> Result<(), PcsDispatchError> {
        let start = Instant::now();
        let result = S::open_committed_dispatched_stream(
            &setup.0,
            state.0.into(),
            static_state,
            opening,
            statics,
            transcript,
            wire,
        );
        state.1.lock().unwrap()[1] += start.elapsed();
        result
    }
    type StaticProverState = S::StaticProverState;
    fn verifier_setup(setup: &Self::ProverSetup) -> &Self::VerifierSetup {
        S::verifier_setup(&setup.0)
    }
    fn commit_static<T: PreparedTranscript>(
        setup: &Self::ProverSetup,
        suite: HashSuite,
        geometry: StaticGeometry,
        rows: &Arc<Vec<BitsRow>>,
        transcript: &mut T,
    ) -> Result<(Self::StaticKey, Self::StaticProverState), Self::Error> {
        S::commit_static(&setup.0, suite, geometry, rows, transcript)
    }

    fn open_static<T: PreparedTranscript>(
        setup: &Self::ProverSetup,
        state: &Self::StaticProverState,
        opening: &StaticOpening<'_>,
        transcript: &mut T,
    ) -> Result<Self::StaticOpeningProof, Self::Error> {
        S::open_static(&setup.0, state, opening, transcript)
    }

    type ProverSetup = (S::ProverSetup, Clock);
    type TraceParameters = S::TraceParameters;

    fn transcript_parameter_set(parameters: &Self::TraceParameters) -> u8 {
        S::transcript_parameter_set(parameters)
    }

    fn registered_parameters(id: u8) -> Option<Self::TraceParameters> {
        S::registered_parameters(id)
    }

    type ProverState = (S::ProverState, Clock);
    #[expect(
        clippy::unwrap_used,
        reason = "a poisoned measurement mutex means the benchmark panicked"
    )]
    fn commit<T: PreparedTranscript>(
        setup: &Self::ProverSetup,
        suite: HashSuite,
        parameters: &Self::TraceParameters,
        geometry: BitsGeometry,
        trace_opening: TraceOpening,
        bits: &Arc<[BitsRow]>,
        transcript: &mut T,
    ) -> Result<(Self::Commitment, Self::ProverState), Self::Error> {
        let start = Instant::now();
        let result = S::commit(
            &setup.0,
            suite,
            parameters,
            geometry,
            trace_opening,
            bits,
            transcript,
        );
        setup.1.lock().unwrap()[0] += start.elapsed();
        result.map(|(commitment, state)| (commitment, (state, Arc::clone(&setup.1))))
    }
    #[expect(
        clippy::unwrap_used,
        reason = "a poisoned measurement mutex means the benchmark panicked"
    )]
    fn open<T: PreparedTranscript>(
        setup: &Self::ProverSetup,
        state: Self::ProverState,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
    ) -> Result<Self::OpeningProof, Self::Error> {
        let start = Instant::now();
        let result = S::open(&setup.0, state.0, opening, transcript);
        state.1.lock().unwrap()[1] += start.elapsed();
        result
    }
    type DispatchState = Self::ProverState;
    fn open_dispatched<T: PreparedTranscript>(
        setup: &Self::ProverSetup,
        state: Self::ProverState,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
    ) -> Result<Self::OpeningProof, PcsDispatchError> {
        Self::open(setup, state, opening, transcript)
            .map_err(|error| PcsDispatchError::Scheme(Box::new(error)))
    }
}
