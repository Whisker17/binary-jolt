//! Protected phase draws consume their nonce at the first squeeze.

use super::{GrindingError, PhaseCursor, PhaseDraws, PhaseSite, PlannedPhase, VectorChallenges};
use crate::{
    error::BinaryJoltVerifierError,
    proof::stream::{Source, Stream},
};
use jolt_field::F128;
use jolt_transcript::FieldTranscript;

pub struct StreamPhases(PhaseCursor);

pub struct Reading<'a, 'wire, S> {
    cursor: &'a mut PhaseCursor,
    stream: &'a mut Stream<'wire, S>,
    failure: Option<BinaryJoltVerifierError>,
}

impl StreamPhases {
    pub fn new(plan: Vec<PlannedPhase>) -> Self {
        Self(PhaseCursor::planned(plan))
    }

    pub fn finish(self) -> Result<(), GrindingError> {
        self.0.finish()
    }

    /// Keep the absolute wire error even when a phase runs through a
    /// relation whose challenge interface returns only GrindingError.
    pub fn with<'wire, S: Source<'wire>, T: FieldTranscript<F128>, R>(
        &mut self,
        stream: &mut Stream<'wire, S>,
        transcript: &mut T,
        run: impl FnOnce(&mut T, &mut Reading<'_, 'wire, S>) -> Result<R, BinaryJoltVerifierError>,
    ) -> Result<R, BinaryJoltVerifierError> {
        let mut reader = Reading {
            cursor: &mut self.0,
            stream,
            failure: None,
        };
        let result = run(transcript, &mut reader);
        reader.failure.map_or(result, Err)
    }
}

impl<'wire, S: Source<'wire>, T: FieldTranscript<F128>> VectorChallenges<T>
    for Reading<'_, 'wire, S>
{
    fn draw(
        &mut self,
        transcript: &mut T,
        site: PhaseSite,
        len: usize,
    ) -> Result<Vec<F128>, GrindingError> {
        self.phase(transcript, site, |draws| draws.point(len))
    }

    fn phase<R, E: From<GrindingError>>(
        &mut self,
        transcript: &mut T,
        site: PhaseSite,
        draw: impl FnOnce(&mut PhaseDraws<'_, T>) -> Result<R, E>,
    ) -> Result<R, E> {
        let bits = self.cursor.enter(site)?;
        let at = self.cursor.next;
        let nonce = self.stream.nonce(bits).map_err(|error| {
            self.failure = Some(error);
            GrindingError::MissingNonce { site: at }
        })?;
        transcript
            .check_public_grind(
                bits.map_or(0, |bits| bits.get().into()),
                nonce.map(u64::from),
            )
            .map_err(|_| GrindingError::PredicateFailed { site: at })?;
        self.cursor.draw(transcript, draw)
    }

    fn replan(&mut self, phases: Vec<PlannedPhase>) -> Result<(), GrindingError> {
        self.cursor.replan(phases)
    }
}
