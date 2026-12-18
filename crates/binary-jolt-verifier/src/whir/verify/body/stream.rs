//! The ordinary WHIR body consumes proof messages in transcript order.

use super::*;
use crate::{
    sponge::extend_lanes,
    whir::{join_wire::batch_bits, wire::Reader},
};
use bytemuck::Pod;

const MALFORMED: WhirError = WhirError::JoinFormatMismatch;

pub(super) struct OpeningReader<'a> {
    messages: Reader<'a>,
    pub(super) hints: HintScratch,
}

impl<'a> OpeningReader<'a> {
    pub(super) fn network(
        bytes: &'a [u8],
        schedule: &Schedule,
        hints: HintScratch,
    ) -> Result<Self, WhirError> {
        let mut messages = Reader::new(bytes);
        let _ = messages
            .optional_nonce(schedule.parameters().bridge_grind_bits)
            .ok_or(MALFORMED)?;
        Ok(Self { messages, hints })
    }

    fn enter<T: FieldTranscript<F128>>(
        &mut self,
        walk: &mut Walk,
        schedule: &Schedule,
        level: &Level,
        i: usize,
        transcript: &mut T,
    ) -> Result<(), WhirError> {
        let reader = &mut self.messages;
        let batch_nonce = reader
            .optional_nonce(batch_bits(schedule, i))
            .ok_or(MALFORMED)?;
        walk.enter(transcript, schedule, i, batch_nonce.value())?;
        walk.fold_read(transcript, level, i, |bits| {
            Ok((
                reader.record(level.kind.fold_form()).ok_or(MALFORMED)?,
                reader.optional_nonce(bits).ok_or(MALFORMED)?.value(),
            ))
        })
    }

    fn complete<T: FieldTranscript<F128>>(
        &mut self,
        walk: &mut Walk,
        schedule: &Schedule,
        level: &Level,
        i: usize,
        transcript: &mut T,
        scratch: &mut MerkleScratch,
    ) -> Result<Option<Vec<OpeningElement>>, WhirError> {
        self.enter(walk, schedule, level, i, transcript)?;
        let reader = &mut self.messages;
        let message = if i + 1 == schedule.levels().len() {
            WhirLevelMessage::Final {
                values: reader
                    .elements(
                        WhirPart::FinalValues,
                        WhirOpeningProof::final_count(schedule).ok_or(MALFORMED)?,
                    )
                    .ok_or(MALFORMED)?,
                overflow: reader
                    .elements(WhirPart::Overflow, level.overflow_len())
                    .ok_or(MALFORMED)?,
            }
        } else {
            WhirLevelMessage::Intermediate {
                root: reader.digest().ok_or(MALFORMED)?,
                overflow: reader
                    .elements(WhirPart::Overflow, level.overflow_len())
                    .ok_or(MALFORMED)?,
                values: reader
                    .elements(WhirPart::LaneValues, schedule.samples_after(i))
                    .ok_or(MALFORMED)?,
            }
        };
        walk.complete(transcript, level, i, &message, scratch, move |transcript| {
            let nonce = self
                .messages
                .optional_nonce(level.grind_bits)
                .ok_or(MALFORMED)?
                .value();
            let Self { messages, hints } = self;
            let (leaf_count, leaf_bytes, digest_bytes) = network_hint_bytes(messages, level)?;
            let positions = Walk::positions(transcript, level, i, nonce)?;
            let hints = network_hints(
                level,
                leaf_count,
                leaf_bytes,
                digest_bytes,
                &mut hints.leaves,
                &mut hints.siblings,
            )?;
            Ok((positions, hints))
        })?;
        Ok(match message {
            WhirLevelMessage::Final { values, .. } => Some(values),
            WhirLevelMessage::Intermediate { .. } => None,
        })
    }
}

impl OpeningBody<'_, '_> {
    #[expect(clippy::too_many_arguments, reason = "opening session and its scratch")]
    pub(super) fn run_streamed<T: FieldTranscript<F128>>(
        schedule: &Schedule,
        state: &WhirVerifierState,
        reader: &mut OpeningReader<'_>,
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
                reader.complete(&mut walk, schedule, level, i, transcript, scratch)?
            {
                final_values = values;
            }
        }
        for (i, &bits) in schedule.parameters().closing_grind_bits.iter().enumerate() {
            let record = reader.messages.record(FoldForm::Scalar).ok_or(MALFORMED)?;
            let nonce = reader
                .messages
                .optional_nonce(bits)
                .ok_or(MALFORMED)?
                .value();
            let _challenge = walk.round(
                record,
                nonce,
                bits,
                transcript,
                &RoundSite {
                    phase: WhirPhase::Closing,
                    level: schedule.levels().len(),
                },
                i,
            )?;
        }
        if !reader.messages.finished() {
            return Err(MALFORMED);
        }
        let omega = bridge(&walk.q)? + walk.weight(&walk.q)?;
        let suffix = walk
            .q
            .get(schedule.mu() - schedule.res()..)
            .ok_or(WhirError::ClosingIdentityMismatch)?;
        if walk.sigma != evaluate(&final_values, suffix)? * omega {
            return Err(WhirError::ClosingIdentityMismatch);
        }
        Ok(())
    }
}

fn network_hint_bytes<'a>(
    reader: &mut Reader<'a>,
    level: &Level,
) -> Result<(usize, &'a [u8], &'a [u8]), WhirError> {
    let leaf_count = reader.count().ok_or(MALFORMED)?;
    let leaves = reader
        .take(leaf_count.checked_mul(level.leaf_bytes).ok_or(MALFORMED)?)
        .ok_or(MALFORMED)?;
    let digest_count = reader.count().ok_or(MALFORMED)?;
    let digests = reader
        .take(digest_count.checked_mul(32).ok_or(MALFORMED)?)
        .ok_or(MALFORMED)?;
    Ok((leaf_count, leaves, digests))
}

pub(super) fn network_hints<'a>(
    level: &Level,
    leaf_count: usize,
    leaves: &'a [u8],
    digests: &'a [u8],
    leaf_lanes: &'a mut Vec<u64>,
    digest_lanes: &'a mut Vec<DigestLanes>,
) -> Result<(LeafView<'a>, SiblingView<'a>), WhirError> {
    let leaves = hint_lanes(leaves, leaf_lanes, WhirPart::Leaves, |[lane]| lane)?;
    let leaves =
        LeafView::new(leaves, level.leaf_bytes / size_of::<u64>(), leaf_count).ok_or(MALFORMED)?;
    let digests = hint_lanes(digests, digest_lanes, WhirPart::Digests, |lanes| lanes)?;
    Ok((leaves, digests))
}

fn hint_lanes<'a, const N: usize, T: Pod>(
    bytes: &'a [u8],
    scratch: &'a mut Vec<T>,
    part: WhirPart,
    from_lanes: impl Fn([u64; N]) -> T,
) -> Result<&'a [T], WhirError> {
    if cfg!(target_endian = "little") {
        if let Ok(lanes) = bytemuck::try_cast_slice(bytes) {
            return Ok(lanes);
        }
    }
    scratch.clear();
    scratch
        .try_reserve_exact(bytes.len() / size_of::<T>())
        .map_err(|_| WhirError::Allocation { part })?;
    extend_lanes(scratch, bytes, from_lanes);
    Ok(scratch)
}
