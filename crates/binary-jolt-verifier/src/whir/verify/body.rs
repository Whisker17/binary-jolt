//! The body of one opening, which its caller runs after the bridge
//! draws: level 0's entry challenges, every level, the closing rounds and the
//! closing identity. A slice-join entrance walks the same levels.

use super::*;
use crate::whir::{
    fold::LeafFold,
    join_wire::batch_bits,
    merkle::{DigestLanes, HintScratch, LeafView, MerkleScratch, SiblingView},
    wire::WhirLevelProof,
};
use ordered::Messages;
use stream::OpeningReader;

pub(super) struct RoundSite {
    pub(super) phase: WhirPhase,
    pub(super) level: usize,
}

/// Level 0's entry challenge: `γ_0` over the commit samples.
pub(super) struct Entry {
    gamma: OpeningElement,
}

impl Entry {
    pub(super) fn draw<T: FieldTranscript<F128>>(
        state: &WhirVerifierState,
        transcript: &mut T,
    ) -> Result<Self, WhirError> {
        let gamma = if state.samples.is_empty() {
            OpeningElement::zero()
        } else {
            draw_element(transcript)?
        };
        record!(scalar("whir.gamma", gamma));
        Ok(Self { gamma })
    }
}

/// One validated opening body; [`Self::new`] checks every dimension before
/// the caller's first draw.
pub(super) struct OpeningBody<'a, 'wire> {
    schedule: &'a Schedule,
    state: &'a WhirVerifierState,
    proof: Evidence<'a, 'wire>,
}

enum Evidence<'a, 'wire> {
    Stream(&'a mut Stream<'wire>),
    Owned(&'a WhirOpeningProof),
    Borrowed(&'a [u8]),
}

mod stream;

pub(super) mod ordered;

impl<'a, 'wire> OpeningBody<'a, 'wire> {
    pub(super) fn streamed(
        schedule: &'a Schedule,
        state: &'a WhirVerifierState,
        input: &'a mut Stream<'wire>,
    ) -> Result<Self, WhirError> {
        let first = schedule.validate_geometry(state.geometry)?;
        WhirCommitment::check_length(
            WhirPart::CommitSamples,
            schedule.commit_samples(),
            state.samples.len(),
        )?;
        check_levels(first, schedule)?;
        Ok(Self {
            schedule,
            state,
            proof: Evidence::Stream(input),
        })
    }

    pub(super) fn new(
        schedule: &'a Schedule,
        state: &'a WhirVerifierState,
        proof: &'a WhirOpeningProof,
    ) -> Result<Self, WhirError> {
        let first = schedule
            .validate_geometry(state.geometry)
            .map_err(|error| {
                if let WhirError::GeometryMismatch { expected, actual } = error {
                    WhirError::GeometryMismatch {
                        expected: actual,
                        actual: expected,
                    }
                } else {
                    error
                }
            })?;
        state.context.validate_parameters(proof.parameters)?;
        proof.validate(schedule)?;
        WhirCommitment::check_length(
            WhirPart::CommitSamples,
            schedule.commit_samples(),
            state.samples.len(),
        )?;
        check_levels(first, schedule)?;
        Ok(Self {
            schedule,
            state,
            proof: Evidence::Owned(proof),
        })
    }

    pub(super) fn borrowed(
        schedule: &'a Schedule,
        state: &'a WhirVerifierState,
        bytes: &'a [u8],
    ) -> Result<Self, WhirError> {
        WhirOpeningProof::first_pass(bytes, schedule).ok_or(WhirError::JoinFormatMismatch)?;
        Self::borrowed_checked(schedule, state, bytes)
    }

    pub(super) fn borrowed_checked(
        schedule: &'a Schedule,
        state: &'a WhirVerifierState,
        bytes: &'a [u8],
    ) -> Result<Self, WhirError> {
        let first = schedule.validate_geometry(state.geometry)?;
        WhirCommitment::check_length(
            WhirPart::CommitSamples,
            schedule.commit_samples(),
            state.samples.len(),
        )?;
        check_levels(first, schedule)?;
        Ok(Self {
            schedule,
            state,
            proof: Evidence::Borrowed(bytes),
        })
    }

    pub(super) fn bridge_bits(&self) -> Option<GrindBits> {
        self.schedule.parameters().bridge_grind_bits
    }

    pub(super) fn bridge_nonce(&mut self) -> Result<Option<u32>, WhirError> {
        match &mut self.proof {
            Evidence::Stream(input) => input
                .nonce(self.schedule.parameters().bridge_grind_bits)
                .map_err(WhirError::wire),
            Evidence::Owned(proof) => Ok(proof.bridge_nonce),
            Evidence::Borrowed(bytes) => {
                use crate::whir::wire::Reader;
                Reader::new(bytes)
                    .optional_nonce(self.schedule.parameters().bridge_grind_bits)
                    .map(|nonce| nonce.value())
                    .ok_or(WhirError::JoinFormatMismatch)
            }
        }
    }

    pub(super) fn entry<T: FieldTranscript<F128>>(
        &self,
        transcript: &mut T,
    ) -> Result<Entry, WhirError> {
        Entry::draw(self.state, transcript)
    }

    /// Walks every level from the first fold of level 0, then checks
    /// `σ = f(q_suffix)·(bridge(q) + Σ batch weights)`.
    pub(super) fn run<T: FieldTranscript<F128>>(
        self,
        transcript: &mut T,
        entry: Entry,
        sigma: OpeningElement,
        scratch: &mut MerkleScratch,
        bridge: impl FnOnce(&[OpeningElement]) -> Result<OpeningElement, WhirError>,
    ) -> Result<(), WhirError> {
        let Self {
            schedule,
            state,
            proof,
        } = self;
        scratch.reserve_for(schedule.levels(), 0)?;
        let proof = match proof {
            Evidence::Stream(input) => {
                let mut messages = Messages {
                    input,
                    hints: std::mem::take(&mut scratch.hints),
                };
                let result =
                    messages.run(schedule, state, transcript, entry, sigma, scratch, bridge);
                scratch.hints = messages.hints;
                return result;
            }
            Evidence::Owned(proof) => proof,
            Evidence::Borrowed(bytes) => {
                let mut reader =
                    OpeningReader::network(bytes, schedule, std::mem::take(&mut scratch.hints))?;
                let result = Self::run_streamed(
                    schedule,
                    state,
                    &mut reader,
                    transcript,
                    entry,
                    sigma,
                    scratch,
                    bridge,
                );
                scratch.hints = reader.hints;
                return result;
            }
        };
        let mut walk = Walk::new(state, schedule, entry, sigma)?;
        for (i, (level, evidence)) in schedule.levels().iter().zip(&proof.levels).enumerate() {
            walk.owned_level(transcript, schedule, level, i, evidence, false, scratch)?;
        }
        let _closing = walk.rounds(
            proof
                .closing_rounds
                .iter()
                .copied()
                .map(RoundRecord::Scalar),
            &proof.closing_nonces,
            &schedule.parameters().closing_grind_bits,
            transcript,
            RoundSite {
                phase: WhirPhase::Closing,
                level: schedule.levels().len(),
            },
        )?;
        let omega = bridge(&walk.q)? + walk.weight(&walk.q)?;
        let final_values = match proof.levels.last().map(|level| &level.message) {
            Some(WhirLevelMessage::Final { values, .. }) => values,
            Some(WhirLevelMessage::Intermediate { .. }) | None => {
                return Err(WhirError::ClosingIdentityMismatch);
            }
        };
        let suffix = walk
            .q
            .get(schedule.mu() - schedule.res()..)
            .ok_or(WhirError::ClosingIdentityMismatch)?;
        let expected = evaluate(final_values, suffix)? * omega;
        record!(fields("whir.closing", &[walk.sigma, expected]));
        if walk.sigma != expected {
            return Err(WhirError::ClosingIdentityMismatch);
        }
        Ok(())
    }
}

/// The running claim of a level walk: `σ`, the fold challenges `q`, every
/// batch `(λ_i, γ_i, claims)` entered so far, the current root and the
/// latest level's fold challenges.
pub(super) struct Walk {
    pub(super) sigma: OpeningElement,
    pub(super) q: Vec<OpeningElement>,
    batches: Vec<(OpeningElement, OpeningElement, ClaimBatch)>,
    pub(super) suite: HashSuite,
    pub(super) root: Digest,
    pub(super) lane_rounds: Vec<FoldChallenges>,
    pending: Option<ClaimBatch>,
    leaf_fold: LeafFold,
}

type LevelQueries<'a> = (Vec<usize>, (LeafView<'a>, SiblingView<'a>));

impl Walk {
    /// Level 0's samples enter as a batch over all `μ` variables, with `γ_0`.
    pub(super) fn new(
        state: &WhirVerifierState,
        schedule: &Schedule,
        entry: Entry,
        sigma: OpeningElement,
    ) -> Result<Self, WhirError> {
        let mut walk = Self {
            sigma,
            q: try_vec(WhirPart::Rounds, schedule.mu())?,
            batches: try_vec(WhirPart::Levels, schedule.levels().len())?,
            suite: state.suite,
            root: state.root,
            lane_rounds: Vec::new(),
            pending: None,
            leaf_fold: LeafFold::default(),
        };
        if !state.samples.is_empty() {
            let mut samples = try_vec(WhirPart::CommitSamples, state.samples.len())?;
            samples.extend_from_slice(&state.samples);
            let claims = ClaimBatch {
                offset: 0,
                c: schedule.mu(),
                positions: Vec::new(),
                values: Vec::new(),
                samples,
            };
            walk.sigma += claims.combination(OpeningElement::zero(), entry.gamma);
            walk.batches
                .push((OpeningElement::zero(), entry.gamma, claims));
        }
        record!(scalar("whir.level0", walk.sigma));
        Ok(walk)
    }

    /// Enters level `i`: the batch site, `λ_i` and `γ_i` of the previous level's deferred claims.
    pub(super) fn enter<T: FieldTranscript<F128>>(
        &mut self,
        transcript: &mut T,
        schedule: &Schedule,
        i: usize,
        nonce: Option<u32>,
    ) -> Result<(), WhirError> {
        let Some(claims) = self.pending.take() else {
            return Ok(());
        };
        check_site(
            transcript,
            batch_bits(schedule, i),
            nonce,
            WhirPhase::Batch,
            i,
            0,
        )?;
        let level = schedule
            .levels()
            .get(i)
            .ok_or(WhirError::InvalidSchedule { level: i })?;
        let lambda = draw_element(transcript)?;
        let gamma = match level.kind {
            LevelKind::Johnson => draw_element(transcript)?,
            LevelKind::Exact | LevelKind::Static0 => OpeningElement::zero(),
        };
        record!(scalar("whir.lambda", lambda));
        record!(scalar("whir.gamma", gamma));
        self.sigma += claims.combination(lambda, gamma);
        self.batches.push((lambda, gamma, claims));
        Ok(())
    }

    pub(super) fn fold<T: FieldTranscript<F128>>(
        &mut self,
        transcript: &mut T,
        level: &Level,
        i: usize,
        rounds: &[RoundRecord],
        nonces: &[Option<u32>],
    ) -> Result<(), WhirError> {
        self.lane_rounds = self.rounds(
            rounds.iter().copied(),
            nonces,
            &level.fold_grind_bits,
            transcript,
            RoundSite {
                phase: WhirPhase::Fold,
                level: i,
            },
        )?;
        Ok(())
    }

    pub(super) fn fold_read<T: FieldTranscript<F128>>(
        &mut self,
        transcript: &mut T,
        level: &Level,
        i: usize,
        mut read: impl FnMut(Option<GrindBits>) -> Result<(RoundRecord, Option<u32>), WhirError>,
    ) -> Result<(), WhirError> {
        record!(scalar("whir.batched", self.sigma));
        self.lane_rounds.clear();
        self.lane_rounds
            .try_reserve_exact(level.k)
            .map_err(|_| WhirError::Allocation {
                part: WhirPart::Rounds,
            })?;
        let site = RoundSite {
            phase: WhirPhase::Fold,
            level: i,
        };
        for (round, &bits) in level.fold_grind_bits.iter().enumerate() {
            let (record, nonce) = read(bits)?;
            let challenge = self.round(record, nonce, bits, transcript, &site, round)?;
            self.lane_rounds.push(challenge);
        }
        Ok(())
    }

    /// Absorbs a level message. An intermediate one gives its root and
    /// samples: every sample point, then the answers.
    #[expect(clippy::type_complexity, reason = "the next root and its samples")]
    fn message<T: FieldTranscript<F128>>(
        transcript: &mut T,
        message: &WhirLevelMessage,
    ) -> Result<Option<(Digest, Vec<(OpeningElement, OpeningElement)>)>, WhirError> {
        match message {
            WhirLevelMessage::Intermediate {
                root,
                overflow,
                values,
            } => {
                record!(message("whir.root"));
                absorb(transcript, &Digest256(*root));
                absorbed_root!(root);
                record!(message("whir.overflow"));
                append_elements(transcript, overflow)?;
                Ok(Some((
                    *root,
                    draw_samples(transcript, WhirPart::LaneValues, values)?,
                )))
            }
            WhirLevelMessage::Final { values, overflow } => {
                record!(message("whir.final"));
                append_elements(transcript, values)?;
                record!(message("whir.overflow"));
                append_elements(transcript, overflow)?;
                Ok(None)
            }
        }
    }

    #[expect(clippy::too_many_arguments, reason = "level geometry and evidence")]
    pub(super) fn owned_level<T: FieldTranscript<F128>>(
        &mut self,
        transcript: &mut T,
        schedule: &Schedule,
        level: &Level,
        i: usize,
        evidence: &WhirLevelProof,
        join_prefix: bool,
        scratch: &mut MerkleScratch,
    ) -> Result<(), WhirError> {
        self.enter(transcript, schedule, i, evidence.batch_nonce)?;
        record!(scalar("whir.batched", self.sigma));
        self.fold(
            transcript,
            level,
            i,
            &evidence.rounds,
            &evidence.round_nonces,
        )?;
        self.complete(
            transcript,
            level,
            i,
            &evidence.message,
            scratch,
            |transcript| {
                if join_prefix && matches!(evidence.message, WhirLevelMessage::Final { .. }) {
                    return Err(WhirError::JoinFormatMismatch);
                }
                let positions = Self::positions(transcript, level, i, evidence.nonce)?;
                Ok((positions, (evidence.leaves.view(), &evidence.digests)))
            },
        )
    }

    /// Absorbs the message and authenticates the opening before deferring its
    /// claims to the next level or checking the final codeword.
    fn complete<'a, T: FieldTranscript<F128>>(
        &mut self,
        transcript: &mut T,
        level: &Level,
        i: usize,
        message: &WhirLevelMessage,
        scratch: &mut MerkleScratch,
        read: impl FnOnce(&mut T) -> Result<LevelQueries<'a>, WhirError>,
    ) -> Result<(), WhirError> {
        let next = Self::message(transcript, message)?;
        let (positions, hints) = read(transcript)?;
        record!(positions(&positions));
        record!(hints(hints.0.iter(), hints.1));
        let values = self.authenticate(level, i, &positions, hints, message.overflow(), scratch)?;
        record!(fields("whir.folded", &values));
        if let Some((root, samples)) = next {
            self.defer(level, root, samples, positions, values);
        } else if let WhirLevelMessage::Final {
            values: coefficients,
            ..
        } = message
        {
            let code = final_code(level.c, level.d, &positions, coefficients)?;
            for ((&position, value), expected) in positions.iter().zip(values).zip(code) {
                if value != expected {
                    return Err(WhirError::FinalCodeMismatch { position });
                }
            }
        }
        Ok(())
    }

    pub(super) fn authenticate(
        &mut self,
        level: &Level,
        i: usize,
        positions: &[usize],
        hints: (LeafView<'_>, SiblingView<'_>),
        overflow: &[OpeningElement],
        scratch: &mut MerkleScratch,
    ) -> Result<Vec<OpeningElement>, WhirError> {
        scratch.verify_multiproof_view(
            self.suite,
            &self.root,
            level.d,
            level.leaf_bytes,
            positions,
            hints,
            i,
        )?;
        self.leaf_fold
            .folded_leaf_view(&self.lane_rounds, positions, hints.0, level.c, overflow)
    }

    fn positions<T: FieldTranscript<F128>>(
        transcript: &mut T,
        level: &Level,
        i: usize,
        nonce: Option<u32>,
    ) -> Result<Vec<usize>, WhirError> {
        check_site(
            transcript,
            level.grind_bits,
            nonce,
            WhirPhase::Positions,
            i,
            0,
        )?;
        draw_positions(transcript, level)
    }

    /// Defers a level's query claims and the next message's samples to the
    /// next level's batch.
    fn defer(
        &mut self,
        level: &Level,
        root: Digest,
        samples: Vec<(OpeningElement, OpeningElement)>,
        positions: Vec<usize>,
        values: Vec<OpeningElement>,
    ) {
        self.root = root;
        self.pending = Some(ClaimBatch {
            offset: self.q.len(),
            c: level.c,
            positions,
            values,
            samples,
        });
    }

    /// `Σ_i` of each entered batch's weight at the suffix of `point` past its
    /// offset.
    pub(super) fn weight(&self, point: &[OpeningElement]) -> Result<OpeningElement, WhirError> {
        let mut weight = OpeningElement::zero();
        for (lambda, gamma, claims) in &self.batches {
            let suffix = point
                .get(claims.offset..)
                .ok_or(WhirError::ClosingIdentityMismatch)?;
            weight += claims.weight(*lambda, *gamma, suffix)?;
        }
        Ok(weight)
    }

    /// Absorbs each record, draws its challenges and updates the claim,
    /// returning the challenges in round order. An affine round draws `a`
    /// and `b`.
    fn rounds<T: FieldTranscript<F128>>(
        &mut self,
        records: impl ExactSizeIterator<Item = RoundRecord>,
        nonces: &[Option<u32>],
        bits: &[Option<GrindBits>],
        transcript: &mut T,
        site: RoundSite,
    ) -> Result<Vec<FoldChallenges>, WhirError> {
        let mut challenges = try_vec(WhirPart::Rounds, records.len())?;
        for (i, ((record, &nonce), &bits)) in records.zip(nonces).zip(bits).enumerate() {
            challenges.push(self.round(record, nonce, bits, transcript, &site, i)?);
        }
        Ok(challenges)
    }
    fn round<T: FieldTranscript<F128>>(
        &mut self,
        record: RoundRecord,
        nonce: Option<u32>,
        bits: Option<GrindBits>,
        transcript: &mut T,
        site: &RoundSite,
        i: usize,
    ) -> Result<FoldChallenges, WhirError> {
        record!(round_message(site.phase));
        record.append(transcript);
        check_site(transcript, bits, nonce, site.phase, site.level, i)?;
        let a = draw_element(transcript)?;
        let round = match record.form() {
            FoldForm::Scalar => FoldChallenges::Scalar { a },
            FoldForm::Affine => FoldChallenges::Affine {
                a,
                b: draw_element(transcript)?,
            },
        };
        record!(fold(site.phase, round));
        self.sigma = round.next_claim(self.sigma, &record)?;
        self.q.push(round.a());
        Ok(round)
    }
}
