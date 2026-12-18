use std::{
    alloc::Layout as AllocLayout,
    sync::{Arc, Mutex, PoisonError},
};

use crate::sumcheck::BINARY_ROUND_ENCODING;
use jolt_field::{CanonicalBytes, Zero, F128};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{
    prove_batch, round_pow_bits, BatchPrelude, DegreeSchedule, ProveRounds, RecordedSumcheck,
    RoundEncoding as JoltRoundEncoding, SequentialRounds, SumcheckError, SumcheckRecorder,
};
use jolt_transcript::{
    Encoding, FieldTranscript, PowSponge, ProverState, ProverTranscript, SpongePow, Transcript,
    UniformBytes, VerificationError, VerifierState, WORD_BYTES,
};
use spongefish::{DuplexSpongeInit, DuplexSpongeInterface};

use super::{
    BatchClaim, Channel, Error, Failure, FieldSource, Op, RoundEncoding, RoundForm, Schedule,
    TranscriptEffect, ValueRange,
};
use crate::LaneKeccak;

const FIELD_BYTES: usize = F128::NUM_BYTES;

/// Claim channels for the wrapped recorder. Both channels reach the same byte-oriented
/// duplex, which can observe message boundaries but cannot identify the calling channel.
#[derive(Clone, Copy, Debug)]
pub struct ClaimChannels {
    /// Channel of input claim messages.
    pub inputs: Channel,
    /// Channel of output claim messages.
    pub outputs: Channel,
}

/// The fresh host transcript used in a schedule dry run.
pub type ExtractionTranscript = ProverState<RecordingSponge>;

type Log = Arc<Mutex<Vec<Event>>>;

/// A lane sponge with an optional log on the live dry-run transcript.
pub struct RecordingSponge {
    lane: LaneKeccak,
    log: Option<Log>,
}

impl Clone for RecordingSponge {
    fn clone(&self) -> Self {
        Self {
            lane: self.lane.clone(),
            log: None,
        }
    }
}

impl DuplexSpongeInit for RecordingSponge {
    fn init(session_id: &[u8; 32]) -> Self {
        Self {
            lane: LaneKeccak::init(session_id),
            log: None,
        }
    }
}

impl DuplexSpongeInterface for RecordingSponge {
    type U = u8;

    fn absorb(&mut self, input: &[u8]) -> &mut Self {
        if let Some(log) = &self.log {
            let mut events = log.lock().unwrap_or_else(PoisonError::into_inner);
            let event = match events.as_slice() {
                [.., Event::Begin(Call::Round(degree)), Event::Absorb(_)]
                    if self.check_nonce(*degree, input) =>
                {
                    Event::SubmittedNonce
                }
                _ => Event::Absorb(input.to_vec()),
            };
            events.push(event);
        }
        let _ = self.lane.absorb(input);
        self
    }

    fn squeeze(&mut self, output: &mut [u8]) -> &mut Self {
        let _ = self.lane.squeeze(output);
        if let Some(log) = &self.log {
            push(log, Event::Squeeze(output.to_vec()));
        }
        self
    }
}

impl RecordingSponge {
    // A recorder can submit a nonce without searching on the live sponge.
    // Use the transcript's check on a snapshot to identify that absorb.
    fn check_nonce(&self, degree: usize, input: &[u8]) -> bool {
        let Ok(word) = <[u8; WORD_BYTES]>::try_from(input) else {
            return false;
        };
        let Ok(bits) = round_pow_bits::<F128, ExtractionTranscript>(degree) else {
            return false;
        };
        let mut verifier = VerifierState::<LaneKeccak>::new(&[0; 32].into(), &0u64, &[]);
        verifier.duplex_sponge_state = self.lane.clone();
        verifier
            .check_submitted_public_grind(bits, Some(u64::from_le_bytes(word)))
            .is_ok()
    }
}

#[expect(
    unsafe_code,
    reason = "delegates the UniformBytes contract to LaneKeccak"
)]
// SAFETY: Session initialization, absorbs and squeezes forward the original
// bytes to LaneKeccak. The log has no effect on the bytes returned.
unsafe impl UniformBytes for RecordingSponge {}

#[expect(unsafe_code, reason = "delegates the PowSponge contract to LaneKeccak")]
// SAFETY: Clones have independent lanes and cursors and perform the same byte
// operations. Nonce search delegates to the unchanged lane snapshot.
unsafe impl PowSponge for RecordingSponge {
    fn search_pow_with(
        &self,
        pow: SpongePow,
        _fallback: impl FnOnce(SpongePow, Self) -> Option<u64>,
    ) -> Option<u64> {
        if let Some(log) = &self.log {
            push(log, Event::Grind(pow.bits()));
        }
        self.lane.search_pow(pow.bits())
    }
}

enum Call {
    Inputs(Vec<F128>),
    Coefficient,
    Round(usize),
    Outputs(Vec<F128>),
}

enum Event {
    Begin(Call),
    End,
    Absorb(Vec<u8>),
    Squeeze(Vec<u8>),
    Grind(u32),
    SubmittedNonce,
    Challenge(F128),
}

fn push(log: &Log, event: Event) {
    log.lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(event);
}

fn observe<T>(log: &Log, call: Call, delegate: impl FnOnce() -> T) -> T {
    push(log, Event::Begin(call));
    let result = delegate();
    push(log, Event::End);
    result
}

fn observe_challenge<E>(
    log: &Log,
    call: Call,
    delegate: impl FnOnce() -> Result<F128, E>,
) -> Result<F128, E> {
    observe(log, call, || {
        let challenge = delegate()?;
        push(log, Event::Challenge(challenge));
        Ok(challenge)
    })
}

fn scalar_draw(bytes: &[u8], challenge: F128) -> bool {
    challenge.encode().as_ref() == bytes
}

/// A sumcheck recorder that delegates to the stage's recorder on an observed transcript.
/// Constructed by [`extract`] for the batch's generated `begin_batch`.
pub struct ScheduleRecorder<R> {
    inner: R,
    log: Log,
}

impl<R: SumcheckRecorder<F128>> SumcheckRecorder<F128> for ScheduleRecorder<R> {
    type Proof = R::Proof;

    fn absorb_input_claims<T: Transcript>(&mut self, input_claims: &[F128], transcript: &mut T) {
        observe(&self.log, Call::Inputs(input_claims.to_vec()), || {
            self.inner.absorb_input_claims(input_claims, transcript);
        });
    }

    fn draw_batching_coefficient<T: FieldTranscript<F128>>(
        &mut self,
        transcript: &mut T,
    ) -> Result<F128, VerificationError> {
        observe_challenge(&self.log, Call::Coefficient, || {
            self.inner.draw_batching_coefficient(transcript)
        })
    }

    fn absorb_round<T>(
        &mut self,
        round_poly: &UnivariatePoly<F128>,
        degree_bound: usize,
        transcript: &mut T,
    ) -> Result<F128, SumcheckError<F128>>
    where
        T: FieldTranscript<F128> + ProverTranscript,
    {
        self.absorb_round_with_encoding(round_poly, degree_bound, BINARY_ROUND_ENCODING, transcript)
    }

    fn absorb_round_with_encoding<T>(
        &mut self,
        round_poly: &UnivariatePoly<F128>,
        degree_bound: usize,
        encoding: JoltRoundEncoding,
        transcript: &mut T,
    ) -> Result<F128, SumcheckError<F128>>
    where
        T: FieldTranscript<F128> + ProverTranscript,
    {
        observe_challenge(&self.log, Call::Round(degree_bound), || {
            self.inner
                .absorb_round_with_encoding(round_poly, degree_bound, encoding, transcript)
        })
    }

    fn finish<T>(
        self,
        outputs: &[F128],
        transcript: &mut T,
    ) -> Result<RecordedSumcheck<F128, Self::Proof>, SumcheckError<F128>>
    where
        T: FieldTranscript<F128> + ProverTranscript,
    {
        observe(&self.log, Call::Outputs(outputs.to_vec()), || {
            self.inner.finish(outputs, transcript)
        })
    }
}

struct Placeholder(Vec<usize>);

impl ProveRounds<F128> for Placeholder {
    fn num_rounds(&self) -> usize {
        self.0.len()
    }

    fn prove_round(
        &mut self,
        _bind: Option<F128>,
        round: usize,
        _previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let degree = self
            .0
            .get(round)
            .ok_or(SumcheckError::WrongNumberOfRounds {
                expected: self.0.len(),
                got: round,
            })?;
        let width = degree
            .checked_add(1)
            .ok_or(SumcheckError::DegreeOverflow { degree: *degree })?;
        Ok(UnivariatePoly::new(vec![F128::zero(); width]))
    }

    fn finish_rounds(&mut self, _bind: F128) -> Result<(), SumcheckError<F128>> {
        Ok(())
    }
}

/// Extract a batch schedule by running its generated `begin_batch`, the shared
/// round loop, and the stage's recorder on a fresh host transcript.
///
/// The stage supplies `begin` over its batch and shape-correct placeholder input
/// claims and challenges. Supply one placeholder (normally zero) per flattened
/// output claim. The engine receives zero member claims after the observed head,
/// since its zero round polynomials must satisfy the round-sum checks.
/// The callback owns validation of the inputs to its generated `begin_batch`.
/// The supplied recorder must use the ordinary clear round wire and grind,
/// and its transcript effects must depend only on the batch shape.
pub fn extract<R, E>(
    recorder: R,
    channels: ClaimChannels,
    degrees: &DegreeSchedule,
    outputs: &[F128],
    begin: impl FnOnce(
        &mut ScheduleRecorder<R>,
        &mut ExtractionTranscript,
    ) -> Result<BatchPrelude<F128>, E>,
) -> Result<Schedule, Error>
where
    R: SumcheckRecorder<F128>,
{
    let rounds =
        u32::try_from(degrees.num_rounds()).map_err(|_| Error::new(0, Failure::SlotOverflow))?;
    let mut widths = Vec::new();
    widths
        .try_reserve_exact(rounds as usize)
        .map_err(|_| Error::new(0, Failure::SlotOverflow))?;
    for degree in degrees.degrees() {
        if degree == 0 {
            return Err(Error::new(0, Failure::ZeroDegree));
        }
        if degree
            .checked_add(1)
            .and_then(|width| AllocLayout::array::<F128>(width).ok())
            .is_none()
        {
            return Err(Error::new(0, Failure::DegreeWidth));
        }
        widths.push(degree);
    }

    let log = Log::default();
    let mut transcript = ExtractionTranscript::new_with_seed(&[0; 32].into(), &0u64, [0; 32]);
    transcript.duplex_sponge_state.log = Some(log.clone());
    let mut recorder = ScheduleRecorder {
        inner: recorder,
        log: log.clone(),
    };
    let dry_run = (|| {
        let mut prelude = begin(&mut recorder, &mut transcript).map_err(|_| Failure::BatchHead)?;
        if prelude.degree_schedule() != degrees {
            return Err(Failure::BatchDegrees);
        }
        for member in &mut prelude.members {
            member.input_claim = F128::zero();
        }
        prelude.claimed_sum = F128::zero();
        let mut members = prelude
            .members
            .iter()
            .map(|member| {
                let mut member_widths = Vec::new();
                for &(offset, rounds) in &member.windows {
                    let end = offset.checked_add(rounds).ok_or(Failure::BatchProve)?;
                    let slice = widths.get(offset..end).ok_or(Failure::BatchProve)?;
                    member_widths.extend_from_slice(slice);
                }
                Ok(Placeholder(member_widths))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut members = members
            .iter_mut()
            .map(|member| member as &mut dyn ProveRounds<F128>)
            .collect::<Vec<_>>();
        let _proved = prove_batch(
            &prelude,
            &mut members,
            &mut SequentialRounds,
            &mut recorder,
            &mut transcript,
        )
        .map_err(|_| Failure::BatchProve)?;
        let _recorded = recorder
            .finish(outputs, &mut transcript)
            .map_err(|_| Failure::BatchProve)?;
        Ok(prelude.members.len())
    })();

    let log = log.lock().unwrap_or_else(PoisonError::into_inner);
    let mut layout = Layout::default();
    for group in log.split(|event| matches!(event, Event::End)) {
        if let Some((first, effects)) = group.split_first() {
            layout
                .record(first, effects, channels)
                .map_err(|kind| Error::new(layout.ops.len(), kind))?;
        }
    }
    let members = dry_run.map_err(|kind| Error::new(layout.ops.len(), kind))?;
    if !transcript.narg_string().is_empty() {
        return Err(Error::new(layout.ops.len(), Failure::RecorderEffects));
    }
    layout.build(members)
}

#[derive(Default)]
struct Layout {
    ops: Vec<Op>,
    values: u32,
    rounds: u32,
    claim: Option<BatchClaim>,
}

impl Layout {
    fn allocate(&mut self, len: u32) -> Result<ValueRange, Failure> {
        let start = self.values;
        self.values = start.checked_add(len).ok_or(Failure::SlotOverflow)?;
        Ok(ValueRange { start, len })
    }

    fn record(
        &mut self,
        start: &Event,
        effects: &[Event],
        channels: ClaimChannels,
    ) -> Result<(), Failure> {
        let call = match start {
            Event::Begin(call) => call,
            Event::Absorb(_) | Event::SubmittedNonce => {
                return Err(Failure::Unrecorded(TranscriptEffect::Absorb));
            }
            Event::Squeeze(_) => return Err(Failure::Unrecorded(TranscriptEffect::Squeeze)),
            Event::Grind(_) => return Err(Failure::Unrecorded(TranscriptEffect::Grind)),
            Event::End | Event::Challenge(_) => return Err(Failure::RecorderEffects),
        };
        match call {
            Call::Inputs(fields) => {
                if self.claim.is_some() {
                    return Err(Failure::ClaimShape);
                }
                let inputs = self.absorbs(effects, fields, channels.inputs, FieldSource::Slots)?;
                self.claim = Some(BatchClaim {
                    inputs,
                    coefficients: ValueRange {
                        start: self.values,
                        len: 0,
                    },
                });
            }
            Call::Coefficient => {
                if !matches!(effects, [Event::Squeeze(bytes), Event::Challenge(challenge)] if scalar_draw(bytes, *challenge))
                {
                    return Err(Failure::RecorderEffects);
                }
                let claim = self.claim.as_mut().ok_or(Failure::ClaimShape)?;
                if self.rounds != 0 || claim.coefficients.len >= claim.inputs.len {
                    return Err(Failure::ClaimShape);
                }
                claim.coefficients.len += 1;
                let into = self.allocate(1)?;
                self.ops.push(Op::Squeeze { into });
            }
            Call::Round(degree) => self.round(*degree, effects)?,
            Call::Outputs(fields) => {
                let _outputs =
                    self.absorbs(effects, fields, channels.outputs, FieldSource::Computed)?;
            }
        }
        Ok(())
    }

    fn absorbs(
        &mut self,
        effects: &[Event],
        fields: &[F128],
        channel: Channel,
        source: FieldSource,
    ) -> Result<ValueRange, Failure> {
        let start = self.values;
        let mut fields_left = fields.iter();
        for event in effects {
            let Event::Absorb(bytes) = event else {
                return Err(Failure::RecorderEffects);
            };
            let (chunks, remainder) = bytes.as_chunks::<FIELD_BYTES>();
            if !remainder.is_empty() {
                return Err(Failure::RecorderEffects);
            }
            let len = u32::try_from(chunks.len()).map_err(|_| Failure::SlotOverflow)?;
            for chunk in chunks {
                let field = fields_left.next().ok_or(Failure::RecorderEffects)?;
                if field.encode().as_ref() != chunk {
                    return Err(Failure::RecorderEffects);
                }
            }
            let values = self.allocate(len)?;
            self.ops.push(Op::Absorb {
                channel,
                values,
                source,
            });
        }
        if fields_left.next().is_some() {
            return Err(Failure::RecorderEffects);
        }
        Ok(ValueRange {
            start,
            len: self.values - start,
        })
    }

    fn round(&mut self, degree: usize, effects: &[Event]) -> Result<(), Failure> {
        let bits = round_pow_bits::<F128, ExtractionTranscript>(degree)
            .map_err(|_| Failure::Difficulty)?;
        let [Event::Absorb(wire), grind @ .., Event::Squeeze(bytes), Event::Challenge(challenge)] =
            effects
        else {
            return Err(Failure::RecorderEffects);
        };
        let (fields, remainder) = wire.as_chunks::<FIELD_BYTES>();
        let valid_grind = match grind {
            [] => bits == 0,
            [Event::Grind(observed), Event::Absorb(nonce), Event::Squeeze(check)] => {
                *observed == bits && nonce.len() == WORD_BYTES && check.len() == WORD_BYTES
            }
            [Event::SubmittedNonce, Event::Squeeze(check)] => check.len() == WORD_BYTES,
            _ => false,
        };
        if fields.len() != degree
            || !remainder.is_empty()
            || wire.iter().any(|&byte| byte != 0)
            || !valid_grind
            || !scalar_draw(bytes, *challenge)
        {
            return Err(Failure::RecorderEffects);
        }
        let round = self.rounds;
        self.rounds = round.checked_add(1).ok_or(Failure::SlotOverflow)?;
        let into = self.allocate(1)?;
        self.ops.extend([
            Op::AbsorbRound {
                round,
                form: RoundForm::Plain { degree },
                encoding: RoundEncoding::Private,
            },
            Op::Grind { bits, nonce: round },
            Op::Squeeze { into },
        ]);
        Ok(())
    }

    fn build(self, members: usize) -> Result<Schedule, Error> {
        let claim = self
            .claim
            .filter(|claim| {
                claim.inputs.len == claim.coefficients.len && claim.inputs.len as usize == members
            })
            .ok_or_else(|| Error::new(self.ops.len(), Failure::ClaimShape))?;
        let mut builder = Schedule::builder(self.values, 0, self.rounds);
        for op in self.ops {
            builder.push(op)?;
        }
        builder.build(Some(claim))
    }
}
