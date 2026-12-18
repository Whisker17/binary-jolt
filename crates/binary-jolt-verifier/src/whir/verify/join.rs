//! Verification of the authenticated slice reset and its single WHIR tail.

use super::body::ordered::Messages;
use super::*;
use crate::transcript::{absorb, Digest256};
use crate::whir::{
    join::{
        draw_join_positions, validate_join_shape, CommittedOpeningProof, EntranceProof, JoinProof,
    },
    join_schedule::{JoinSchedule, Selection},
    join_wire::schedules,
};

pub(super) enum CommittedEvidence<'a, 'wire> {
    Stream(&'a mut Stream<'wire>),
    Owned(&'a CommittedOpeningProof),
    TwoSpans { trace: &'a [u8], statics: &'a [u8] },
}

const MALFORMED: WhirError = WhirError::JoinFormatMismatch;

enum CommittedBody<'a, 'wire> {
    StreamTwo(&'a mut Stream<'wire>),
    TwoRecursions(OpeningBody<'a, 'wire>, OpeningBody<'a, 'wire>),
    Join(&'a JoinSchedule, JoinEvidence<'a, 'wire>),
}

impl WhirBits {
    /// Opens the trace and reusable static table in the publicly selected format.
    pub fn verify_committed<T: FieldTranscript<F128>>(
        state: WhirVerifierState,
        static_state: &WhirStaticState,
        opening: &BitsOpening<'_>,
        statics: &StaticOpening<'_>,
        proof: CommittedInput<'_, Self>,
        transcript: &mut T,
    ) -> Result<(), WhirError> {
        Self::verify_committed_in(
            state,
            static_state,
            opening,
            statics,
            proof,
            transcript,
            &mut MerkleScratch::default(),
        )
    }

    pub(super) fn verify_committed_in<T: FieldTranscript<F128>>(
        state: WhirVerifierState,
        static_state: &WhirStaticState,
        opening: &BitsOpening<'_>,
        statics: &StaticOpening<'_>,
        proof: CommittedInput<'_, Self>,
        transcript: &mut T,
        scratch: &mut MerkleScratch,
    ) -> Result<(), WhirError> {
        let context = state
            .context
            .committed(state.geometry, static_state.geometry)?;
        let (selection, wire_trace, static_schedule) = schedules(context)?;
        let owned;
        let evidence = match proof {
            CommittedInput::Owned(proof) => CommittedEvidence::Owned(proof),
            CommittedInput::Compact { bytes, .. } => match &selection {
                Selection::TwoRecursions => {
                    CommittedOpeningProof::first_pass_body(
                        bytes,
                        &wire_trace,
                        &static_schedule,
                        &selection,
                    )
                    .ok_or(MALFORMED)?;
                    let (trace, statics) =
                        CommittedOpeningProof::two_sections(bytes).ok_or(MALFORMED)?;
                    CommittedEvidence::TwoSpans { trace, statics }
                }
                Selection::Join(_) => {
                    owned = CommittedOpeningProof::read_selected(
                        bytes,
                        context.parameters,
                        (&selection, &wire_trace, &static_schedule),
                    )
                    .ok_or(MALFORMED)?;
                    CommittedEvidence::Owned(&owned)
                }
            },
        };
        Self::committed_with_selection(
            state,
            static_state,
            opening,
            statics,
            evidence,
            (static_schedule, selection, Some(&wire_trace)),
            (transcript, scratch),
        )
    }

    pub(super) fn verify_committed_stream<T: FieldTranscript<F128>>(
        state: WhirVerifierState,
        static_state: &WhirStaticState,
        opening: &BitsOpening<'_>,
        statics: &StaticOpening<'_>,
        input: &mut Stream<'_>,
        transcript: &mut T,
        scratch: &mut MerkleScratch,
    ) -> Result<(), WhirError> {
        let context = state
            .context
            .committed(state.geometry, static_state.geometry)?;
        let (selection, trace, statics_schedule) = schedules(context)?;
        Self::committed_with_selection(
            state,
            static_state,
            opening,
            statics,
            CommittedEvidence::Stream(input),
            (statics_schedule, selection, Some(&trace)),
            (transcript, scratch),
        )
    }

    /// Verifies a test-selected committed format with an optional static schedule override.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn verify_committed_with_selection<T: FieldTranscript<F128>>(
        state: WhirVerifierState,
        static_state: &WhirStaticState,
        opening: &BitsOpening<'_>,
        statics: &StaticOpening<'_>,
        proof: &CommittedOpeningProof,
        (selection, static_schedule): (Selection, Option<Schedule>),
        transcript: &mut T,
    ) -> Result<(), WhirError> {
        let static_schedule = match static_schedule {
            Some(schedule) => schedule,
            None => Schedule::static_opening(static_state.geometry)?,
        };
        Self::committed_with_selection(
            state,
            static_state,
            opening,
            statics,
            CommittedEvidence::Owned(proof),
            (static_schedule, selection, None),
            (transcript, &mut MerkleScratch::default()),
        )
    }

    pub(super) fn committed_with_selection<T: FieldTranscript<F128>>(
        state: WhirVerifierState,
        static_state: &WhirStaticState,
        opening: &BitsOpening<'_>,
        statics: &StaticOpening<'_>,
        proof: CommittedEvidence<'_, '_>,
        (static_schedule, selection, wire_trace): (Schedule, Selection, Option<&Schedule>),
        (transcript, scratch): (&mut T, &mut MerkleScratch),
    ) -> Result<(), WhirError> {
        if opening.geometry != state.geometry {
            return Err(WhirError::GeometryMismatch {
                expected: state.geometry,
                actual: opening.geometry,
            });
        }
        if statics.geometry != static_state.geometry {
            return Err(WhirError::StaticGeometryMismatch {
                expected: static_state.geometry,
                actual: statics.geometry,
            });
        }
        // Committed mode opens the trace source its selection fixes,
        // so the commitment must have been verified for that opening.
        let trace_schedule = state.context.schedule();
        if let OracleContext::Trace(context) = &state.context {
            if let Some(wire_trace) = wire_trace {
                if trace_schedule != wire_trace {
                    return Err(WhirError::InvalidSchedule { level: 0 });
                }
            } else {
                context.check_committed(state.geometry)?;
            }
        }
        WhirCommitment::check_length(
            WhirPart::CommitSamples,
            trace_schedule.commit_samples(),
            state.samples.len(),
        )?;
        let bridge_bits = selection.bridge_grind_bits(trace_schedule);
        if matches!(selection, Selection::Join(_)) {
            for (source, schedule) in [
                (&state, trace_schedule),
                (&static_state.state, &static_schedule),
            ] {
                let first = schedule.validate_geometry(source.geometry)?;
                check_levels(first, schedule)?;
                WhirCommitment::check_length(
                    WhirPart::CommitSamples,
                    schedule.commit_samples(),
                    source.samples.len(),
                )?;
            }
        }
        // The static body of two recursions grinds no bridge of its own: the
        // joint site protects the one joint phase.
        let static_schedule = match &selection {
            Selection::TwoRecursions => static_schedule.into_body(),
            Selection::Join(_) => static_schedule,
        };
        let (bridge_nonce, body) = match (&selection, proof) {
            (Selection::TwoRecursions, CommittedEvidence::Stream(input)) => (
                input.nonce(bridge_bits).map_err(WhirError::wire)?,
                CommittedBody::StreamTwo(input),
            ),
            (Selection::Join(schedule), CommittedEvidence::Stream(input)) => (
                input.nonce(bridge_bits).map_err(WhirError::wire)?,
                CommittedBody::Join(
                    schedule,
                    JoinEvidence::Stream(Messages {
                        input,
                        hints: std::mem::take(&mut scratch.hints),
                    }),
                ),
            ),
            (
                Selection::TwoRecursions,
                CommittedEvidence::Owned(CommittedOpeningProof::TwoRecursions { trace, statics }),
            ) => (
                trace.bridge_nonce,
                CommittedBody::TwoRecursions(
                    OpeningBody::new(trace_schedule, &state, trace)?,
                    OpeningBody::new(&static_schedule, &static_state.state, statics)?,
                ),
            ),
            (
                Selection::Join(schedule),
                CommittedEvidence::Owned(CommittedOpeningProof::Joined(proof)),
            ) => {
                validate_join_shape(trace_schedule, &static_schedule, schedule, proof)?;
                (
                    proof.bridge_nonce,
                    CommittedBody::Join(schedule, JoinEvidence::Native(proof)),
                )
            }
            (Selection::TwoRecursions, CommittedEvidence::TwoSpans { trace, statics }) => {
                use crate::whir::wire::Reader;
                let nonce = Reader::new(trace)
                    .optional_nonce(trace_schedule.parameters().bridge_grind_bits)
                    .ok_or(WhirError::JoinFormatMismatch)?
                    .value();
                (
                    nonce,
                    CommittedBody::TwoRecursions(
                        OpeningBody::borrowed(trace_schedule, &state, trace)?,
                        OpeningBody::borrowed(&static_schedule, &static_state.state, statics)?,
                    ),
                )
            }
            _ => return Err(WhirError::JoinFormatMismatch),
        };
        let mut partials = [F128::zero(); 128];
        let claim = opening.claim(&mut partials)?;
        claim.validate_geometry(opening.geometry)?;
        let bytecode = statics.geometry.embed(Face::Bytecode, &statics.bytecode)?;
        let image = statics
            .image
            .as_ref()
            .map(|claim| statics.geometry.embed(Face::Image, claim))
            .transpose()?;
        let bytecode_slices = statics
            .geometry
            .face_slices(Face::Bytecode, &statics.bytecode)?;
        let image_slices = statics
            .image
            .as_ref()
            .map(|claim| statics.geometry.face_slices(Face::Image, claim))
            .transpose()?;
        validate_nonce(bridge_bits, bridge_nonce, WhirPhase::Bridge, 0, 0)?;
        check_site(
            transcript,
            bridge_bits,
            bridge_nonce,
            WhirPhase::Bridge,
            0,
            0,
        )?;
        // `α_T` and the trace's `γ_0`, then `α_B` and, with
        // an image face, `α_I` and `λ_S`.
        let alpha_T = draw_element(transcript)?;
        let trace_entry = Entry::draw(&state, transcript)?;
        let alpha_B = draw_element(transcript)?;
        let image_bridge = if let Some(slices) = &image_slices {
            let alpha = draw_element(transcript)?;
            let lambda = draw_element(transcript)?;
            Some((alpha, lambda, lambda * tau(slices, alpha)))
        } else {
            None
        };
        let static_entry = Entry::draw(&static_state.state, transcript)?;
        let sigma_T = tau(claim.partials, alpha_T);
        let sigma_S = tau(&bytecode_slices, alpha_B)
            + image_bridge.map_or(F128::zero(), |(_, _, value)| value);
        let trace_weight = |q: &[OpeningElement]| {
            let mut weight = BridgeWeight::new();
            for (r, a) in std::iter::once(&claim.column_point_high)
                .chain(claim.row_point)
                .zip(q)
            {
                weight.absorb(*r, *a);
            }
            weight.finish(alpha_T)
        };
        let static_weight = |q: &[OpeningElement]| {
            let mut left = BridgeWeight::new();
            for (r_B, a) in bytecode.iter().zip(q) {
                left.absorb(*r_B, *a);
            }
            let mut value = left.finish(alpha_B);
            if let Some((point, (alpha, lambda, _))) = image.as_ref().zip(image_bridge) {
                let mut weight = BridgeWeight::new();
                for (r, a) in point.iter().zip(q) {
                    weight.absorb(*r, *a);
                }
                value += lambda * weight.finish(alpha);
            }
            value
        };
        match body {
            CommittedBody::StreamTwo(input) => {
                let trace = OpeningBody::streamed(trace_schedule, &state, input)?;
                trace.run(transcript, trace_entry, sigma_T, scratch, |q| {
                    Ok(trace_weight(q))
                })?;
                let statics = OpeningBody::streamed(&static_schedule, &static_state.state, input)?;
                statics.run(transcript, static_entry, sigma_S, scratch, |q| {
                    Ok(static_weight(q))
                })
            }
            CommittedBody::TwoRecursions(trace, statics) => {
                scratch.reserve_for(
                    trace_schedule
                        .levels()
                        .iter()
                        .chain(static_schedule.levels()),
                    0,
                )?;
                trace.run(transcript, trace_entry, sigma_T, scratch, |q| {
                    Ok(trace_weight(q))
                })?;
                statics.run(transcript, static_entry, sigma_S, scratch, |q| {
                    Ok(static_weight(q))
                })
            }
            CommittedBody::Join(schedule, proof) => {
                let (trace_proof, static_proof) = match &proof {
                    JoinEvidence::Stream(_) => (EntranceEvidence::Stream, EntranceEvidence::Stream),
                    JoinEvidence::Native(proof) => (
                        EntranceEvidence::Native(&proof.trace),
                        EntranceEvidence::Native(&proof.statics),
                    ),
                };
                let trace = Source {
                    state: &state,
                    schedule: trace_schedule,
                    count: schedule.trace_count,
                    proof: trace_proof,
                };
                let statics = Source {
                    state: &static_state.state,
                    schedule: &static_schedule,
                    count: schedule.static_count,
                    proof: static_proof,
                };
                Self::joined(
                    [
                        (trace, trace_entry, sigma_T),
                        (statics, static_entry, sigma_S),
                    ],
                    schedule,
                    proof,
                    trace_weight,
                    static_weight,
                    transcript,
                    scratch,
                )
            }
        }
    }

    /// The entrances, `h_root`, the tail's commit samples, the common
    /// positions, `λ_join`, then the tail's entry and body.
    fn joined<T: FieldTranscript<F128>>(
        sources: [(Source<'_>, Entry, OpeningElement); 2],
        schedule: &JoinSchedule,
        mut proof: JoinEvidence<'_, '_>,
        trace_weight: impl Fn(&[OpeningElement]) -> OpeningElement,
        static_weight: impl Fn(&[OpeningElement]) -> OpeningElement,
        transcript: &mut T,
        scratch: &mut MerkleScratch,
    ) -> Result<(), WhirError> {
        let [(trace_source, trace_entry, sigma_T), (static_source, static_entry, sigma_S)] =
            sources;
        let [trace_level, static_level] =
            scratch.reserve_join(trace_source.schedule, static_source.schedule, schedule)?;
        let suite = trace_source.state.suite;
        if static_source.state.suite != suite {
            return Err(WhirError::HashSuiteMismatch {
                expected: suite,
                actual: static_source.state.suite,
            });
        }
        let (mut trace, trace_opening) =
            trace_source.walk(trace_entry, sigma_T, transcript, scratch, &mut proof)?;
        let (mut statics, static_opening) =
            static_source.walk(static_entry, sigma_S, transcript, scratch, &mut proof)?;
        let root = match &mut proof {
            JoinEvidence::Stream(reader) => reader.input.digest().map_err(WhirError::wire)?,
            JoinEvidence::Native(proof) => proof.h_root,
        };
        absorb(transcript, &Digest256(root));
        absorbed_root!(&root);
        // A Johnson tail's commit samples on `M + 1` variables.
        let samples = match &mut proof {
            JoinEvidence::Stream(reader) => draw_samples(
                transcript,
                WhirPart::CommitSamples,
                &reader
                    .input
                    .vector(schedule.tail.commit_samples())
                    .map_err(WhirError::wire)?,
            )?,
            JoinEvidence::Native(proof) => {
                draw_samples(transcript, WhirPart::CommitSamples, &proof.samples)?
            }
        };
        let position_nonce = match &mut proof {
            JoinEvidence::Stream(reader) => reader.nonce(schedule.gq)?,
            JoinEvidence::Native(proof) => proof.position_nonce,
        };
        check_site(
            transcript,
            schedule.gq,
            position_nonce,
            WhirPhase::Positions,
            0,
            0,
        )?;
        let [trace_positions, static_positions] =
            draw_join_positions(transcript, schedule, trace_level, static_level)?;
        let trace_values = trace_opening.values(
            &mut trace,
            trace_level,
            &trace_positions,
            schedule.query_count,
            scratch,
            &mut proof,
        )?;
        let static_values = static_opening.values(
            &mut statics,
            static_level,
            &static_positions,
            schedule.query_count,
            scratch,
            &mut proof,
        )?;
        let batch_nonce = match &mut proof {
            JoinEvidence::Stream(reader) => reader.nonce(schedule.gb)?,
            JoinEvidence::Native(proof) => proof.batch_nonce,
        };
        check_site(transcript, schedule.gb, batch_nonce, WhirPhase::Batch, 0, 0)?;
        let lambda = draw_element(transcript)?;
        let mut coefficient = lambda * lambda;
        let mut sigma = trace.sigma + lambda * statics.sigma;
        for value in trace_values.iter().chain(&static_values) {
            sigma += coefficient * *value;
            coefficient *= lambda;
        }
        let tail_state = WhirVerifierState {
            geometry: BitsGeometry {
                log_rows: schedule.m,
            },
            suite,
            root,
            samples,
            context: OracleContext::Geometry(schedule.tail.clone()),
        };
        let tail = match proof {
            JoinEvidence::Stream(reader) => {
                scratch.hints = reader.hints;
                OpeningBody::streamed(&schedule.tail, &tail_state, reader.input)?
            }
            JoinEvidence::Native(proof) => {
                OpeningBody::new(&schedule.tail, &tail_state, &proof.tail)?
            }
        };
        // `γ_join` follows `λ_join`.
        let entry = tail.entry(transcript)?;
        tail.run(transcript, entry, sigma, scratch, |q| {
            let (selector, slices) = q.split_first().ok_or(WhirError::ClosingIdentityMismatch)?;
            let weight = |residual: &Walk,
                          level: &Level,
                          positions: &[usize],
                          bridge: &dyn Fn(&[OpeningElement]) -> OpeningElement,
                          initial: OpeningElement,
                          query_start: OpeningElement|
             -> Result<OpeningElement, WhirError> {
                let (subcube, padding) = slices
                    .split_at_checked(level.c)
                    .ok_or(WhirError::ClosingIdentityMismatch)?;
                let mut point = try_vec(WhirPart::Rounds, residual.q.len() + subcube.len())?;
                point.extend_from_slice(&residual.q);
                point.extend_from_slice(subcube);
                let mut value = initial * (bridge(&point) + residual.weight(&point)?);
                let queries =
                    QueryWeights::new(subcube).ok_or(WhirError::ClosingIdentityMismatch)?;
                let mut coefficient = query_start;
                for &position in positions {
                    value += coefficient * queries.at(position as u32);
                    coefficient *= lambda;
                }
                Ok(padding
                    .iter()
                    .fold(value, |value, a| value * (OpeningElement::one() + *a)))
            };
            let mut static_start = lambda * lambda;
            for _ in &trace_positions {
                static_start *= lambda;
            }
            Ok((OpeningElement::one() + *selector)
                * weight(
                    &trace,
                    trace_level,
                    &trace_positions,
                    &trace_weight,
                    OpeningElement::one(),
                    lambda * lambda,
                )?
                + *selector
                    * weight(
                        &statics,
                        static_level,
                        &static_positions,
                        &static_weight,
                        lambda,
                        static_start,
                    )?)
        })
    }
}

enum JoinEvidence<'a, 'wire> {
    Stream(Messages<'a, 'wire>),
    Native(&'a JoinProof),
}

enum EntranceEvidence<'a> {
    Stream,
    Native(&'a EntranceProof),
}

enum EntranceOpening<'a> {
    Stream(Vec<OpeningElement>),
    Native(&'a EntranceProof),
}

impl EntranceOpening<'_> {
    fn values(
        self,
        walk: &mut Walk,
        level: &Level,
        positions: &[usize],
        queries: usize,
        scratch: &mut MerkleScratch,
        proof: &mut JoinEvidence<'_, '_>,
    ) -> Result<Vec<OpeningElement>, WhirError> {
        match self {
            Self::Stream(overflow) => {
                let JoinEvidence::Stream(reader) = proof else {
                    return Err(MALFORMED);
                };
                let hints = reader.hints(level, positions, Some(queries))?;
                walk.authenticate(level, 0, positions, hints, &overflow, scratch)
            }
            Self::Native(proof) => walk.authenticate(
                level,
                0,
                positions,
                (proof.leaves.view(), &proof.digests),
                &proof.overflow,
                scratch,
            ),
        }
    }
}

struct Source<'a> {
    state: &'a WhirVerifierState,
    schedule: &'a Schedule,
    count: usize,
    proof: EntranceEvidence<'a>,
}

impl<'a> Source<'a> {
    /// Walks the source through its entrance folds, then absorbs the entrance
    /// overflow, which precedes the join root.
    fn walk<T: FieldTranscript<F128>>(
        &self,
        entry: Entry,
        sigma: OpeningElement,
        transcript: &mut T,
        scratch: &mut MerkleScratch,
        proof: &mut JoinEvidence<'_, '_>,
    ) -> Result<(Walk, EntranceOpening<'a>), WhirError> {
        let mut walk = Walk::new(self.state, self.schedule, entry, sigma)?;
        let proof = match self.proof {
            EntranceEvidence::Stream => {
                let JoinEvidence::Stream(reader) = proof else {
                    return Err(MALFORMED);
                };
                for (i, level) in self.schedule.levels().iter().take(self.count).enumerate() {
                    if i + 1 == self.count {
                        reader.enter(&mut walk, self.schedule, level, i, transcript)?;
                        let overflow = reader
                            .input
                            .vector(level.overflow_len())
                            .map_err(WhirError::wire)?;
                        append_elements(transcript, &overflow)?;
                        return Ok((walk, EntranceOpening::Stream(overflow)));
                    }
                    let _ =
                        reader.complete(&mut walk, self.schedule, level, i, transcript, scratch)?;
                }
                return Err(MALFORMED);
            }
            EntranceEvidence::Native(proof) => proof,
        };
        for (i, level) in self.schedule.levels().iter().take(self.count).enumerate() {
            if let Some(evidence) = proof.prefix.get(i) {
                walk.owned_level(transcript, self.schedule, level, i, evidence, true, scratch)?;
            } else {
                walk.enter(transcript, self.schedule, i, proof.batch_nonce)?;
                walk.fold(transcript, level, i, &proof.rounds, &proof.round_nonces)?;
            }
        }
        append_elements(transcript, &proof.overflow)?;
        Ok((walk, EntranceOpening::Native(proof)))
    }
}
