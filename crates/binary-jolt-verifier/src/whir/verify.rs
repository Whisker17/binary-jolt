//! Transcript-coupled verification of the WHIR opening (`docs/book/src/02-commitment.md`).

use self::body::{Entry, OpeningBody, Walk};
use super::claim_batch::ClaimBatch;
use super::field::{OpeningElement, OpeningField};
use super::{
    bridge::{tau, BridgeWeight},
    challenge::{append_elements, draw_element, draw_positions},
    code::{final_code, fold_tree, DomainTable, QueryWeights},
    error::{try_vec, WhirError, WhirPart, WhirPhase},
    fold::{FoldChallenges, FoldForm, RoundRecord},
    join::{CommittedOpeningProof, JoinContext},
    merkle::{Digest, MerkleScratch},
    params::{Level, LevelKind, OracleContext, ParameterSet, Schedule, TraceContext, TraceOpening},
    wire::{
        validate_nonce, StaticOpeningProof, WhirCommitment, WhirLevelMessage, WhirOpeningProof,
        WhirOpeningSpan,
    },
};
use crate::admission::{wire_bound::BackendWireBound, AdmissionError};
use crate::error::{BinaryJoltVerifierError, ProofDecodeError};
use crate::grinding::GrindBits;
use crate::hash_suite::HashSuite;
use crate::proof::stream::Stream;
use crate::transcript::{absorb, Digest256};
use crate::{
    commitment::{
        BitsCommitmentScheme, BitsGeometry, BitsOpening, CommittedInput, Face, OpeningInput,
        OpeningRequest, StaticGeometry, StaticOpening,
    },
    grinding::check as check_pow,
    points::PointsError,
};
use binary_jolt_arith::Configuration;
use jolt_field::{One, Zero, F128};
use jolt_transcript::FieldTranscript;

/// Hash-based bit-table commitment with frozen public schedules
/// (`docs/book/src/02-commitment.md`, "Parameters").
pub struct WhirBits;

#[cfg(feature = "test-utils")]
#[path = "test_utils.rs"]
pub mod test_utils;

/// Commit-time geometry, authenticated root and the commit samples `(z, y)`
/// of a Johnson level 0. Consumed by opening.
#[derive(Debug)]
pub struct WhirVerifierState {
    geometry: BitsGeometry,
    suite: HashSuite,
    root: Digest,
    samples: Vec<(OpeningElement, OpeningElement)>,
    context: OracleContext,
}

/// Exact static face geometry and the reusable authenticated level-zero state.
#[derive(Debug)]
pub struct WhirStaticState {
    geometry: StaticGeometry,
    state: WhirVerifierState,
}

impl WhirStaticState {
    /// Commit sample points recomputed from the program key's static
    /// transcript; a static opening has none.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn sample_point(&self) -> Vec<OpeningElement> {
        self.state.sample_point()
    }
}

impl WhirVerifierState {
    pub(crate) fn opening_span<'a>(&self, bytes: &'a [u8]) -> Option<WhirOpeningSpan<'a>> {
        let span = WhirOpeningSpan::read_prefix(bytes, self.context.schedule())?;
        (span.as_bytes().len() == bytes.len()).then_some(span)
    }

    /// The commit sample points `z_1, z_2` drawn after the root.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn sample_point(&self) -> Vec<OpeningElement> {
        self.samples.iter().map(|&(z, _)| z).collect()
    }
}

impl WhirCommitment {
    /// The body omits the parameter marker. Admission supplies the parameter set.
    pub fn read_stream(
        input: &mut Stream<'_>,
        parameters: ParameterSet,
        samples: usize,
    ) -> Result<Self, BinaryJoltVerifierError> {
        Ok(Self {
            parameters,
            root: input.digest()?,
            samples: input.vector(samples)?,
        })
    }
}

impl BitsCommitmentScheme for WhirBits {
    const BACKEND_ID: Option<u16> = Some(1);

    type VerifierSetup = ();
    type Commitment = WhirCommitment;
    type VerifierState = WhirVerifierState;
    type OpeningProof = WhirOpeningProof;
    type Error = WhirError;
    type StaticKey = WhirCommitment;
    type StaticState = WhirStaticState;
    type StaticOpeningProof = StaticOpeningProof;
    type CommittedOpeningProof = CommittedOpeningProof;

    fn planned_backend_bound(
        geometry: BitsGeometry,
        statics: Option<StaticGeometry>,
        configuration: Configuration,
        commitment: &WhirCommitment,
    ) -> Result<Option<BackendWireBound>, ProofDecodeError> {
        Self::backend_wire_bound(geometry, statics, configuration, commitment.parameters).map(Some)
    }

    fn trace_backend_bound(
        geometry: BitsGeometry,
        statics: Option<StaticGeometry>,
        configuration: Configuration,
        parameter_set: u8,
    ) -> Result<Option<BackendWireBound>, ProofDecodeError> {
        let parameters =
            ParameterSet::trace(parameter_set).map_err(|_| ProofDecodeError::Scheme)?;
        Self::backend_wire_bound(geometry, statics, configuration, parameters).map(Some)
    }

    fn read_stream_commitment(
        stream: &mut Stream<'_>,
        geometry: BitsGeometry,
        opening: TraceOpening,
        parameter_set: u8,
    ) -> Result<Self::Commitment, BinaryJoltVerifierError> {
        let parameters =
            ParameterSet::trace(parameter_set).map_err(|_| ProofDecodeError::Scheme)?;
        let schedule = TraceContext::for_opening(geometry, parameters, opening)
            .map_err(|_| ProofDecodeError::Scheme)?
            .into_schedule();
        WhirCommitment::read_stream(stream, parameters, schedule.commit_samples())
    }

    fn verify_trace_stream<T: FieldTranscript<F128>>(
        _setup: &Self::VerifierSetup,
        state: Self::VerifierState,
        static_state: Option<&Self::StaticState>,
        request: &OpeningRequest<'_>,
        stream: &mut Stream<'_>,
        (transcript, scratch): (&mut T, &mut MerkleScratch),
    ) -> Result<(), BinaryJoltVerifierError> {
        match (static_state, &request.statics) {
            (None, None) => {
                Self::verify_opening_stream(state, &request.trace, stream, transcript, scratch)
            }
            (Some(key), Some(statics)) => Self::verify_committed_stream(
                state,
                key,
                &request.trace,
                statics,
                stream,
                transcript,
                scratch,
            )
            .map_err(WhirError::into_verifier),
            _ => Err(BinaryJoltVerifierError::ProofShape(
                ProofDecodeError::ProofShape,
            )),
        }
    }

    fn preparse_planned_backend(
        commitment: &[u8],
        opening: &[u8],
        geometry: BitsGeometry,
        trace_opening: TraceOpening,
        configuration: Configuration,
    ) -> Result<Option<BackendWireBound>, ProofDecodeError> {
        let parameters = WhirCommitment::first_pass(commitment, geometry, trace_opening)
            .ok_or(ProofDecodeError::Scheme)?;
        let bound = if let Some(static_geometry) = trace_opening.statics() {
            let context = JoinContext {
                geometry,
                static_geometry,
                parameters,
            };
            let bound = BackendWireBound::committed(context, configuration)
                .map_err(AdmissionError::from)?;
            bound
                .check_committed(opening, context, configuration)
                .map_err(AdmissionError::from)?;
            bound
        } else {
            let schedule = TraceContext::for_opening(geometry, parameters, trace_opening)
                .map_err(|_| ProofDecodeError::Scheme)?
                .into_schedule();
            let bound = BackendWireBound::for_public_schedule(&schedule, parameters)
                .map_err(AdmissionError::from)?;
            bound
                .opening
                .check_encoding(opening, &schedule)
                .map_err(AdmissionError::from)?;
            bound
        };
        Ok(Some(bound))
    }

    fn write_committed_opening(
        proof: &CommittedOpeningProof,
        out: &mut Vec<u8>,
        geometry: BitsGeometry,
        static_geometry: StaticGeometry,
        configuration: Configuration,
        commitment: &WhirCommitment,
    ) -> Result<(), WhirError> {
        proof.write(
            out,
            JoinContext {
                geometry,
                static_geometry,
                parameters: commitment.parameters,
            },
            configuration,
        )
    }

    fn read_committed_opening(
        bytes: &[u8],
        geometry: BitsGeometry,
        static_geometry: StaticGeometry,
        configuration: Configuration,
        commitment: &WhirCommitment,
    ) -> Option<CommittedOpeningProof> {
        CommittedOpeningProof::read(
            bytes,
            JoinContext {
                geometry,
                static_geometry,
                parameters: commitment.parameters,
            },
            configuration,
        )
    }

    fn verify_committed_opening<T: FieldTranscript<F128>>(
        _setup: &(),
        state: WhirVerifierState,
        static_state: &WhirStaticState,
        opening: &BitsOpening<'_>,
        statics: &StaticOpening<'_>,
        proof: CommittedInput<'_, Self>,
        transcript: &mut T,
    ) -> Option<Result<(), WhirError>> {
        Some(Self::verify_committed(
            state,
            static_state,
            opening,
            statics,
            proof,
            transcript,
        ))
    }

    fn verify_trace_opening_in<T: FieldTranscript<F128>>(
        setup: &(),
        state: WhirVerifierState,
        static_state: Option<&WhirStaticState>,
        request: &OpeningRequest<'_>,
        proof: OpeningInput<'_, Self>,
        (transcript, scratch): (&mut T, &mut MerkleScratch),
    ) -> Result<(), BinaryJoltVerifierError> {
        let result = match (static_state, &request.statics, proof) {
            (None, None, OpeningInput::Public(proof)) => {
                Self::verify_owned_opening_in(state, &request.trace, proof, transcript, scratch)
            }
            (Some(static_state), Some(statics), OpeningInput::Committed(proof)) => {
                Self::verify_committed_in(
                    state,
                    static_state,
                    &request.trace,
                    statics,
                    proof,
                    transcript,
                    scratch,
                )
            }
            (_, _, proof) => {
                return Self::verify_trace_opening(
                    setup,
                    state,
                    static_state,
                    request,
                    proof,
                    transcript,
                );
            }
        };
        result.map_err(|error| BinaryJoltVerifierError::Opening(Box::new(error)))
    }

    fn read_opening(
        bytes: &[u8],
        geometry: BitsGeometry,
        opening: TraceOpening,
        commitment: &WhirCommitment,
    ) -> Option<WhirOpeningProof> {
        WhirOpeningProof::read_for(bytes, geometry, commitment.parameters, opening)
    }

    fn read_commitment(
        bytes: &[u8],
        geometry: BitsGeometry,
        opening: TraceOpening,
    ) -> Option<WhirCommitment> {
        WhirCommitment::read_for(bytes, geometry, opening)
    }

    fn verify_commit<T: FieldTranscript<F128>>(
        _setup: &(),
        suite: HashSuite,
        geometry: BitsGeometry,
        opening: TraceOpening,
        commitment: &WhirCommitment,
        transcript: &mut T,
    ) -> Result<WhirVerifierState, WhirError> {
        Self::commit_with_context(
            suite,
            geometry,
            OracleContext::Trace(TraceContext::for_opening(
                geometry,
                commitment.parameters,
                opening,
            )?),
            commitment,
            transcript,
        )
    }

    fn verify_static_commit<T: FieldTranscript<F128>>(
        _setup: &(),
        suite: HashSuite,
        geometry: StaticGeometry,
        key: &WhirCommitment,
        transcript: &mut T,
    ) -> Result<WhirStaticState, WhirError> {
        let schedule = Schedule::static_table(geometry)?;
        let state = Self::commit_with_context(
            suite,
            geometry.table(),
            OracleContext::Geometry(schedule),
            key,
            transcript,
        )?;
        Ok(WhirStaticState { geometry, state })
    }

    fn check_borrowed_opening(
        bytes: &[u8],
        geometry: BitsGeometry,
        trace_opening: TraceOpening,
        _configuration: Configuration,
        commitment: &WhirCommitment,
    ) -> Option<Result<(), ProofDecodeError>> {
        let valid = if let Some(static_geometry) = trace_opening.statics() {
            CommittedOpeningProof::first_pass(
                bytes,
                JoinContext {
                    geometry,
                    static_geometry,
                    parameters: commitment.parameters,
                },
            )
            .is_some()
        } else {
            TraceContext::for_opening(geometry, commitment.parameters, trace_opening)
                .ok()
                .and_then(|context| WhirOpeningProof::first_pass(bytes, &context.into_schedule()))
                .is_some()
        };
        Some(valid.then_some(()).ok_or(ProofDecodeError::Scheme))
    }

    fn verify_opening<T: FieldTranscript<F128>>(
        _setup: &(),
        state: WhirVerifierState,
        opening: &BitsOpening<'_>,
        proof: &WhirOpeningProof,
        transcript: &mut T,
    ) -> Result<(), WhirError> {
        Self::opening(
            state.context.schedule().clone(),
            state,
            opening,
            proof,
            transcript,
        )
    }
}

impl WhirBits {
    /// Framed commitment and opening bytes of a trace committed under
    /// `parameters` and opened publicly, or with the committed program of
    /// `statics` when there is one.
    pub(crate) fn backend_wire_bound(
        geometry: BitsGeometry,
        statics: Option<StaticGeometry>,
        configuration: Configuration,
        parameters: ParameterSet,
    ) -> Result<BackendWireBound, ProofDecodeError> {
        let bound = match statics {
            Some(static_geometry) => BackendWireBound::committed(
                JoinContext {
                    geometry,
                    static_geometry,
                    parameters,
                },
                configuration,
            ),
            None => BackendWireBound::public(geometry, parameters),
        }
        .map_err(AdmissionError::from)?;
        Ok(bound)
    }

    /// Checks static face claims against the key's reusable commit state.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn verify_static_opening<T: FieldTranscript<F128>>(
        _setup: &(),
        state: &WhirStaticState,
        opening: &StaticOpening<'_>,
        proof: &StaticOpeningProof,
        transcript: &mut T,
    ) -> Result<(), WhirError> {
        Self::verify_static_opening_observed(state, opening, proof, transcript, |_| {})
    }

    /// Observes the verifier's initial static claim for independent algebra checks.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn verify_static_opening_observed<T: FieldTranscript<F128>>(
        state: &WhirStaticState,
        opening: &StaticOpening<'_>,
        proof: &StaticOpeningProof,
        transcript: &mut T,
        on_sigma: impl FnOnce(OpeningElement),
    ) -> Result<(), WhirError> {
        let schedule = |geometry| {
            proof.validate_context(geometry)?;
            Schedule::static_opening(geometry)
        };
        Self::static_opening(
            state,
            opening,
            proof.opening(),
            schedule,
            transcript,
            on_sigma,
        )
    }

    /// Verifies a static opening against an explicit schedule, such as the
    /// production one with a Johnson later level. This test-only schedule has
    /// no soundness claim.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn verify_static_opening_with_schedule<T: FieldTranscript<F128>>(
        state: &WhirStaticState,
        opening: &StaticOpening<'_>,
        proof: &WhirOpeningProof,
        schedule: Schedule,
        transcript: &mut T,
    ) -> Result<(), WhirError> {
        Self::static_opening(state, opening, proof, |_| Ok(schedule), transcript, |_| {})
    }

    #[cfg(any(test, feature = "test-utils"))]
    fn static_opening<T: FieldTranscript<F128>>(
        state: &WhirStaticState,
        opening: &StaticOpening<'_>,
        proof: &WhirOpeningProof,
        schedule: impl FnOnce(StaticGeometry) -> Result<Schedule, WhirError>,
        transcript: &mut T,
        on_sigma: impl FnOnce(OpeningElement),
    ) -> Result<(), WhirError> {
        if opening.geometry != state.geometry {
            return Err(WhirError::StaticGeometryMismatch {
                expected: state.geometry,
                actual: opening.geometry,
            });
        }
        let geometry = opening.geometry;
        let schedule = schedule(geometry)?;
        let bytecode = geometry.embed(Face::Bytecode, &opening.bytecode)?;
        let image = opening
            .image
            .as_ref()
            .map(|claim| geometry.embed(Face::Image, claim))
            .transpose()?;
        let bytecode_slices = geometry.face_slices(Face::Bytecode, &opening.bytecode)?;
        let image_slices = opening
            .image
            .as_ref()
            .map(|claim| geometry.face_slices(Face::Image, claim))
            .transpose()?;
        let bridge_bits = schedule.parameters().bridge_grind_bits;
        let body = OpeningBody::new(&schedule, &state.state, proof)?;
        check_site(
            transcript,
            bridge_bits,
            proof.bridge_nonce,
            WhirPhase::Bridge,
            0,
            0,
        )?;
        // `α_B`, then `α_I` and `λ_S` with an image face, all in the
        // bridge phase.
        let alpha_B = draw_element(transcript)?;
        let image_bridge = if let Some(slices) = &image_slices {
            let alpha = draw_element(transcript)?;
            let lambda = draw_element(transcript)?;
            Some((alpha, lambda, lambda * tau(slices, alpha)))
        } else {
            None
        };
        let sigma = tau(&bytecode_slices, alpha_B)
            + image_bridge.map_or(F128::zero(), |(_, _, value)| value);
        on_sigma(sigma);
        let entry = body.entry(transcript)?;
        body.run(
            transcript,
            entry,
            sigma,
            &mut MerkleScratch::default(),
            |q| {
                let mut bridge_B = BridgeWeight::new();
                for (r_B, a) in bytecode.iter().zip(q) {
                    bridge_B.absorb(*r_B, *a);
                }
                let mut value = bridge_B.finish(alpha_B);
                if let Some((point, (alpha, lambda, _))) = image.as_ref().zip(image_bridge) {
                    let mut weight = BridgeWeight::new();
                    for (r, a) in point.iter().zip(q) {
                        weight.absorb(*r, *a);
                    }
                    value += lambda * weight.finish(alpha);
                }
                Ok(value)
            },
        )
    }

    /// Explicit-schedule test entry point under SHA3-256. The transcript must
    /// already bind the geometry, just as at the production trait entry point.
    #[cfg(feature = "test-utils")]
    pub fn verify_commit_with_schedule<T: FieldTranscript<F128>>(
        geometry: BitsGeometry,
        schedule: Schedule,
        commitment: &WhirCommitment,
        transcript: &mut T,
    ) -> Result<WhirVerifierState, WhirError> {
        Self::verify_commit_with_schedule_in(
            HashSuite::Sha3_256,
            geometry,
            schedule,
            commitment,
            transcript,
        )
    }

    /// [`Self::verify_commit_with_schedule`] under `suite`.
    #[cfg(feature = "test-utils")]
    pub fn verify_commit_with_schedule_in<T: FieldTranscript<F128>>(
        suite: HashSuite,
        geometry: BitsGeometry,
        schedule: Schedule,
        commitment: &WhirCommitment,
        transcript: &mut T,
    ) -> Result<WhirVerifierState, WhirError> {
        Self::commit_with_context(
            suite,
            geometry,
            OracleContext::Geometry(schedule),
            commitment,
            transcript,
        )
    }

    /// Verifies with the same explicit schedule used by the test commit entry
    /// point. This test-only schedule has no soundness claim. The transcript
    /// must bind the opening request before this call.
    #[cfg(feature = "test-utils")]
    pub fn verify_opening_with_schedule<T: FieldTranscript<F128>>(
        schedule: Schedule,
        state: WhirVerifierState,
        opening: &BitsOpening<'_>,
        proof: &WhirOpeningProof,
        transcript: &mut T,
    ) -> Result<(), WhirError> {
        Self::opening(schedule, state, opening, proof, transcript)
    }

    fn commit_with_context<T: FieldTranscript<F128>>(
        suite: HashSuite,
        geometry: BitsGeometry,
        context: OracleContext,
        commitment: &WhirCommitment,
        transcript: &mut T,
    ) -> Result<WhirVerifierState, WhirError> {
        let schedule = context.schedule();
        let first = schedule.validate_geometry(geometry)?;
        context.validate_parameters(commitment.parameters)?;
        commitment.validate(schedule)?;
        // Check all explicit-schedule dimensions before transcript draws or shifts.
        check_levels(first, schedule)?;
        absorb(transcript, &Digest256(commitment.root));
        absorbed_root!(&commitment.root);
        // The points of both samples after `root_0`, then their values.
        Ok(WhirVerifierState {
            geometry,
            suite,
            root: commitment.root,
            samples: draw_samples(transcript, WhirPart::CommitSamples, &commitment.samples)?,
            context,
        })
    }

    fn opening<T: FieldTranscript<F128>>(
        schedule: Schedule,
        state: WhirVerifierState,
        opening: &BitsOpening<'_>,
        proof: &WhirOpeningProof,
        transcript: &mut T,
    ) -> Result<(), WhirError> {
        let body = OpeningBody::new(&schedule, &state, proof)?;
        Self::opening_body(
            &state,
            opening,
            body,
            transcript,
            &mut MerkleScratch::default(),
        )
    }

    /// Verifies a canonically framed opening, copying each level's leaves and
    /// digests into reusable aligned buffers for authentication and folding.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn verify_opening_bytes<T: FieldTranscript<F128>>(
        state: WhirVerifierState,
        opening: &BitsOpening<'_>,
        bytes: &[u8],
        transcript: &mut T,
    ) -> Result<(), WhirError> {
        let body = OpeningBody::borrowed(state.context.schedule(), &state, bytes)?;
        Self::opening_body(
            &state,
            opening,
            body,
            transcript,
            &mut MerkleScratch::default(),
        )
    }

    /// Consumes one ordinary opening, leaving the caller's next section untouched.
    pub fn verify_opening_stream<T: FieldTranscript<F128>>(
        state: WhirVerifierState,
        opening: &BitsOpening<'_>,
        stream: &mut Stream<'_>,
        transcript: &mut T,
        scratch: &mut MerkleScratch,
    ) -> Result<(), BinaryJoltVerifierError> {
        let body = OpeningBody::streamed(state.context.schedule(), &state, stream)
            .map_err(WhirError::into_verifier)?;
        Self::opening_body(&state, opening, body, transcript, scratch)
            .map_err(WhirError::into_verifier)
    }

    pub(crate) fn verify_opening_span<T: FieldTranscript<F128>>(
        state: WhirVerifierState,
        opening: &BitsOpening<'_>,
        span: WhirOpeningSpan<'_>,
        transcript: &mut T,
        scratch: &mut MerkleScratch,
    ) -> Result<(), WhirError> {
        let body =
            OpeningBody::borrowed_checked(state.context.schedule(), &state, span.as_bytes())?;
        Self::opening_body(&state, opening, body, transcript, scratch)
    }

    pub(crate) fn verify_owned_opening_in<T: FieldTranscript<F128>>(
        state: WhirVerifierState,
        opening: &BitsOpening<'_>,
        proof: &WhirOpeningProof,
        transcript: &mut T,
        scratch: &mut MerkleScratch,
    ) -> Result<(), WhirError> {
        let body = OpeningBody::new(state.context.schedule(), &state, proof)?;
        Self::opening_body(&state, opening, body, transcript, scratch)
    }

    fn opening_body<T: FieldTranscript<F128>>(
        state: &WhirVerifierState,
        opening: &BitsOpening<'_>,
        mut body: OpeningBody<'_, '_>,
        transcript: &mut T,
        scratch: &mut MerkleScratch,
    ) -> Result<(), WhirError> {
        if opening.geometry != state.geometry {
            return Err(WhirError::GeometryMismatch {
                expected: state.geometry,
                actual: opening.geometry,
            });
        }
        let mut partials = [F128::zero(); 128];
        let claim = opening.claim(&mut partials)?;
        claim.validate_geometry(opening.geometry)?;
        let bridge_bits = body.bridge_bits();
        let bridge_nonce = body.bridge_nonce()?;
        check_site(
            transcript,
            bridge_bits,
            bridge_nonce,
            WhirPhase::Bridge,
            0,
            0,
        )?;
        let alpha = draw_element(transcript)?;
        record!(scalar("whir.alpha", alpha));
        let entry = body.entry(transcript)?;
        body.run(
            transcript,
            entry,
            tau(claim.partials, alpha),
            scratch,
            |q| {
                let mut bridge = BridgeWeight::new();
                for (r, a) in std::iter::once(&claim.column_point_high)
                    .chain(claim.row_point)
                    .zip(q)
                {
                    bridge.absorb(*r, *a);
                }
                Ok(bridge.finish(alpha))
            },
        )
    }
}

/// The dimension checks of a domain table for the first level that covers
/// every level, without building the table, and the Johnson geometry:
/// `k ≤ K` and `K + k < n` at a Johnson level.
fn check_levels(first: &Level, schedule: &Schedule) -> Result<(), WhirError> {
    DomainTable::<OpeningElement>::check_dimensions(first.c, first.d)?;
    for (i, level) in schedule.levels().iter().enumerate() {
        DomainTable::<OpeningElement>::check_covered(first.c, first.d, level.c, level.d)?;
        if level.kind.fold_form() == FoldForm::Affine
            && (level.k > 1 << level.c || (1usize << level.c) + level.k >= 1 << level.d)
        {
            return Err(WhirError::InvalidSchedule { level: i });
        }
    }
    Ok(())
}

/// Draws a point for each sample value, then absorbs the values: the commit
/// samples, a level's samples and the join samples.
fn draw_samples<T: FieldTranscript<F128>>(
    transcript: &mut T,
    part: WhirPart,
    values: &[OpeningElement],
) -> Result<Vec<(OpeningElement, OpeningElement)>, WhirError> {
    let mut samples = try_vec(part, values.len())?;
    for &value in values {
        samples.push((draw_element(transcript)?, value));
    }
    record!(message("whir.ood"));
    append_elements(transcript, values)?;
    Ok(samples)
}

fn check_site<T: FieldTranscript<F128>>(
    transcript: &mut T,
    bits: Option<GrindBits>,
    nonce: Option<u32>,
    phase: WhirPhase,
    level: usize,
    round: usize,
) -> Result<(), WhirError> {
    validate_nonce(bits, nonce, phase, level, round)?;
    if let Some((bits, nonce)) = bits.zip(nonce) {
        check_pow(transcript, bits, nonce).map_err(|_| WhirError::PhaseProofOfWork {
            phase,
            level,
            round,
        })?;
    }
    Ok(())
}

pub(super) fn point_error(error: PointsError) -> WhirError {
    match error {
        PointsError::Allocation { .. } => WhirError::Allocation {
            part: WhirPart::LaneValues,
        },
        PointsError::Dimension { expected, actual } => WhirError::Shape {
            part: WhirPart::Rounds,
            expected,
            actual,
        },
        PointsError::Index { index, variables } => WhirError::Shape {
            part: WhirPart::FinalValues,
            expected: variables,
            actual: index,
        },
        PointsError::MissingColumn { column } => WhirError::Shape {
            part: WhirPart::Columns,
            expected: 256,
            actual: column,
        },
        error @ (PointsError::BytecodeAperture(_)
        | PointsError::BytecodeConfiguration { .. }
        | PointsError::PublicWordOutsideMask { .. }
        | PointsError::TableIndex { .. }
        | PointsError::MissingFactor { .. }
        | PointsError::RamOrderDuplicate { .. }
        | PointsError::RamOrderMissing { .. }) => WhirError::PointEvaluation(error),
    }
}

/// Evaluates the multilinear extension of `values`, zero beyond their length,
/// at a low-variable-first point. An index outside the point's hypercube is
/// rejected as by [`eq_index`](crate::points::eq_index).
fn evaluate(
    values: &[OpeningElement],
    point: &[OpeningElement],
) -> Result<OpeningElement, WhirError> {
    let variables = point.len();
    let first_outside = if variables > usize::BITS as usize {
        Some(0)
    } else {
        1usize
            .checked_shl(variables as u32)
            .filter(|&size| values.len() > size)
    };
    if let Some(index) = first_outside.filter(|_| !values.is_empty()) {
        return Err(point_error(PointsError::Index { index, variables }));
    }
    fold_multilinear(values, point)
}

/// Folds `f = f_0 + p·(f_1 − f_0)` low variable first, `2^m − 1` products for
/// `2^m` values, then scales by `1 − p_l` for each coordinate past `m`, where
/// the zero extension's high half vanishes. A length that is not a power of two
/// is zero-padded first. Requires `values.len() <= 2^point.len()`, which
/// [`evaluate`] checks.
fn fold_multilinear(
    values: &[OpeningElement],
    point: &[OpeningElement],
) -> Result<OpeningElement, WhirError> {
    if values.is_empty() {
        return Ok(OpeningElement::zero());
    }
    let m = values.len().next_power_of_two().trailing_zeros() as usize;
    let (low, high) = point.split_at_checked(m).ok_or(WhirError::Shape {
        part: WhirPart::FinalValues,
        expected: point.len(),
        actual: m,
    })?;
    let half = (1usize << m) >> 1;
    let mut scratch = try_vec(WhirPart::FinalValues, half)?;
    scratch.resize(half, OpeningElement::zero());
    let mut fold = |values: &[OpeningElement]| {
        fold_tree(values, low, &mut scratch, |f_0, f_1, p| {
            f_0.add_product(p, f_1 - f_0)
        })
        .ok_or(WhirError::Shape {
            part: WhirPart::FinalValues,
            expected: 32,
            actual: m,
        })
    };
    let folded = if values.len().is_power_of_two() {
        fold(values)?
    } else {
        let mut padded = try_vec(WhirPart::FinalValues, 1usize << m)?;
        padded.extend_from_slice(values);
        padded.resize(1usize << m, OpeningElement::zero());
        fold(&padded)?
    };
    Ok(high
        .iter()
        .fold(folded, |value, p| value * (OpeningElement::one() - *p)))
}

mod body;
mod join;
mod snapshot;

#[cfg(test)]
#[expect(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    reason = "tests assert checked geometry and deliberately mutate bounded fixtures"
)]
mod tests;
