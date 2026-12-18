//! Drawn positions determine the exact rows and missing siblings on the wire.

use super::*;
use crate::whir::{merkle::sibling_count, params::Queries};

const MALFORMED: WhirError = WhirError::JoinFormatMismatch;

pub(in crate::whir::verify) struct Messages<'a, 'wire> {
    pub(in crate::whir::verify) input: &'a mut Stream<'wire>,
    pub(in crate::whir::verify) hints: HintScratch,
}

impl Messages<'_, '_> {
    pub(in crate::whir::verify) fn nonce(
        &mut self,
        bits: Option<GrindBits>,
    ) -> Result<Option<u32>, WhirError> {
        self.input.nonce(bits).map_err(WhirError::wire)
    }

    fn record(
        &mut self,
        form: FoldForm,
        bits: Option<GrindBits>,
    ) -> Result<(RoundRecord, Option<u32>), WhirError> {
        let (bytes, nonce) = self
            .input
            .round(form.slots(), bits)
            .map_err(WhirError::wire)?;
        let mut fields = bytes.lanes().map(OpeningElement::from_raw);
        let mut field = || fields.next().ok_or(MALFORMED);
        let record = match form {
            FoldForm::Scalar => RoundRecord::Scalar([field()?, field()?]),
            FoldForm::Affine => RoundRecord::Affine([field()?, field()?, field()?, field()?]),
        };
        Ok((record, nonce))
    }

    pub(in crate::whir::verify) fn enter<T: FieldTranscript<F128>>(
        &mut self,
        walk: &mut Walk,
        schedule: &Schedule,
        level: &Level,
        i: usize,
        transcript: &mut T,
    ) -> Result<(), WhirError> {
        if walk.pending.is_some() {
            walk.enter(
                transcript,
                schedule,
                i,
                self.nonce(batch_bits(schedule, i))?,
            )?;
        }
        walk.fold_read(transcript, level, i, |bits| {
            self.record(level.kind.fold_form(), bits)
        })
    }

    pub(in crate::whir::verify) fn hints(
        &mut self,
        level: &Level,
        positions: &[usize],
        common: Option<usize>,
    ) -> Result<(LeafView<'_>, SiblingView<'_>), WhirError> {
        let count = positions.len();
        let capacity = level.query_capacity_with(common).ok_or(MALFORMED)?;
        if count == 0 || count > capacity || !level.leaf_bytes.is_multiple_of(8) {
            return Err(MALFORMED);
        }
        let siblings = match level.queries {
            Queries::All if count == capacity => 0,
            Queries::All => return Err(MALFORMED),
            Queries::Count(_) => sibling_count(level.d, positions).ok_or(MALFORMED)?,
        };
        let leaves = self
            .input
            .rows(count, level.leaf_bytes)
            .map_err(WhirError::wire)?;
        let digests = self.input.siblings(siblings).map_err(WhirError::wire)?;
        stream::network_hints(
            level,
            count,
            leaves,
            digests,
            &mut self.hints.leaves,
            &mut self.hints.siblings,
        )
    }

    pub(in crate::whir::verify) fn complete<T: FieldTranscript<F128>>(
        &mut self,
        walk: &mut Walk,
        schedule: &Schedule,
        level: &Level,
        i: usize,
        transcript: &mut T,
        scratch: &mut MerkleScratch,
    ) -> Result<Option<Vec<OpeningElement>>, WhirError> {
        self.enter(walk, schedule, level, i, transcript)?;
        let message = if i + 1 == schedule.levels().len() {
            WhirLevelMessage::Final {
                values: self
                    .input
                    .vector(WhirOpeningProof::final_count(schedule).ok_or(MALFORMED)?)
                    .map_err(WhirError::wire)?,
                overflow: self
                    .input
                    .vector(level.overflow_len())
                    .map_err(WhirError::wire)?,
            }
        } else {
            WhirLevelMessage::Intermediate {
                root: self.input.digest().map_err(WhirError::wire)?,
                overflow: self
                    .input
                    .vector(level.overflow_len())
                    .map_err(WhirError::wire)?,
                values: self
                    .input
                    .vector(schedule.samples_after(i))
                    .map_err(WhirError::wire)?,
            }
        };
        walk.complete(transcript, level, i, &message, scratch, move |transcript| {
            let nonce = self.nonce(level.grind_bits)?;
            let positions = Walk::positions(transcript, level, i, nonce)?;
            let hints = self.hints(level, &positions, None)?;
            Ok((positions, hints))
        })?;
        Ok(match message {
            WhirLevelMessage::Final { values, .. } => Some(values),
            WhirLevelMessage::Intermediate { .. } => None,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "opening state, transcript and bridge weights"
    )]
    pub(in crate::whir::verify) fn run<T: FieldTranscript<F128>>(
        &mut self,
        schedule: &Schedule,
        state: &WhirVerifierState,
        transcript: &mut T,
        entry: Entry,
        sigma: OpeningElement,
        scratch: &mut MerkleScratch,
        bridge: impl FnOnce(&[OpeningElement]) -> Result<OpeningElement, WhirError>,
    ) -> Result<(), WhirError> {
        let mut walk = Walk::new(state, schedule, entry, sigma)?;
        let mut final_values = Vec::new();
        for (i, level) in schedule.levels().iter().enumerate() {
            if let Some(values) =
                self.complete(&mut walk, schedule, level, i, transcript, scratch)?
            {
                final_values = values;
            }
        }
        let site = RoundSite {
            phase: WhirPhase::Closing,
            level: schedule.levels().len(),
        };
        for (i, &bits) in schedule.parameters().closing_grind_bits.iter().enumerate() {
            let (record, nonce) = self.record(FoldForm::Scalar, bits)?;
            let _challenge = walk.round(record, nonce, bits, transcript, &site, i)?;
        }
        let omega = bridge(&walk.q)? + walk.weight(&walk.q)?;
        let suffix = walk
            .q
            .get(schedule.mu() - schedule.res()..)
            .ok_or(WhirError::ClosingIdentityMismatch)?;
        let expected = evaluate(&final_values, suffix)? * omega;
        record!(fields("whir.closing", &[walk.sigma, expected]));
        if walk.sigma != expected {
            return Err(WhirError::ClosingIdentityMismatch);
        }
        Ok(())
    }
}
