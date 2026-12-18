#![cfg(feature = "schedule")]
#![expect(
    unexpected_cfgs,
    reason = "SumcheckBatch emits an allocative gate for consumer crates that support it"
)]
#![expect(
    clippy::unwrap_used,
    reason = "tests require successful fixture construction and execution"
)]

use binary_jolt_transcript::sumcheck::{
    append_scheduled_round, BinaryDegreeSchedule, BINARY_ROUND_ENCODING,
};
use std::{cell::Cell, iter, vec::IntoIter};

use binary_jolt_transcript::schedule::{
    extract, run_host, Channel, ClaimChannels, Error, Failure, FieldSource, Op, OpSink,
    ProducerInputs, RoundMessage, Schedule, TranscriptEffect, Values,
};
use binary_jolt_transcript::LaneKeccak;
use jolt_claims::protocols::jolt::geometry::instruction::InstructionReadRafDimensions;
use jolt_claims::protocols::jolt::relations::instruction::{
    InstructionReadRafChallenges, InstructionReadRafInputClaims,
};
use jolt_field::{JoltField, One, Zero, F128 as F};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{
    prove_batch, round_pow_bits, BatchPrelude, ClearSumcheckRecorder, CompressedSumcheckProof,
    DegreeSchedule, ProveRounds, RecordedSumcheck, RoundEncoding, SequentialRounds, SumcheckError,
    SumcheckRecorder,
};
use jolt_transcript::{
    Encoding, FieldTranscript, ProverState, ProverTranscript, Transcript, VerificationError,
    MAX_POW_BITS,
};
use jolt_verifier::stages::relations::{
    ConcreteSumcheck, SumcheckBatch, SumcheckInputPoints, SumcheckOutputPoints,
};
use jolt_verifier::stages::stage5::InstructionReadRaf;
use jolt_verifier::VerifierError;
use proptest::prelude::*;
use serde::de::value::{Error as ValueError, MapDeserializer};
use serde::Deserialize;

type Tape = ProverState<LaneKeccak>;

const CLEAR: ClaimChannels = ClaimChannels {
    inputs: Channel::Private,
    outputs: Channel::Private,
};
const PUBLIC_OUTPUTS: ClaimChannels = ClaimChannels {
    outputs: Channel::Public,
    ..CLEAR
};

fn tape() -> Tape {
    Tape::new_with_seed(&[0x37; 32].into(), &71u64, [0x46; 32])
}

#[derive(Clone)]
pub struct TestMember<F: JoltField> {
    relation: InstructionReadRaf<F>,
    rounds: usize,
    degree: usize,
}

impl TestMember<F> {
    fn new(rounds: usize, degree: usize) -> Self {
        Self {
            relation: InstructionReadRaf::new(
                InstructionReadRafDimensions::try_from((5, 128, 3)).unwrap(),
            ),
            rounds,
            degree,
        }
    }
}

impl<F: JoltField> ConcreteSumcheck<F> for TestMember<F> {
    type Symbolic = <InstructionReadRaf<F> as ConcreteSumcheck<F>>::Symbolic;

    fn symbolic(&self) -> &Self::Symbolic {
        self.relation.symbolic()
    }

    fn rounds(&self) -> usize {
        self.rounds
    }
    fn degree(&self) -> usize {
        self.degree
    }
    fn round_degrees(&self) -> Result<Vec<usize>, SumcheckError<F>> {
        Ok(vec![self.degree; self.rounds])
    }

    fn derive_opening_points(
        &self,
        point: &[F],
        inputs: &SumcheckInputPoints<F, Self>,
    ) -> Result<SumcheckOutputPoints<F, Self>, VerifierError> {
        self.relation.derive_opening_points(point, inputs)
    }
}

#[derive(SumcheckBatch)]
#[sumcheck_batch(
    round_encoding = "scheduled_width",
    no_draw_challenges,
    no_opening_values
)]
pub struct MixedSumchecks<F: JoltField> {
    linear: TestMember<F>,
    cubic: Option<TestMember<F>>,
}

#[derive(SumcheckBatch)]
#[sumcheck_batch(round_encoding = "scheduled_width")]
pub struct OptionalSumchecks<F: JoltField> {
    member: Option<TestMember<F>>,
}

fn inputs(value: u128) -> InstructionReadRafInputClaims<F> {
    InstructionReadRafInputClaims {
        lookup_output: F::from_raw(value),
        left_lookup_operand: F::from_raw(2),
        right_lookup_operand: F::from_raw(3),
    }
}

#[derive(Default)]
struct PublicOutputRecorder<'a> {
    clear: ClearSumcheckRecorder<F>,
    behavior: RecorderBehavior<'a>,
}

#[derive(Clone, Copy, Default)]
enum RecorderBehavior<'a> {
    #[default]
    Public,
    NargOutput,
    ShiftCoefficient,
    ShiftRoundChallenge,
    CaptureNonce(&'a Cell<Option<u64>>),
    SubmitNonce(u64),
    OversizedNonce,
}

impl SumcheckRecorder<F> for PublicOutputRecorder<'_> {
    type Proof = CompressedSumcheckProof<F>;

    fn absorb_input_claims<T: Transcript>(&mut self, claims: &[F], transcript: &mut T) {
        self.clear.absorb_input_claims(claims, transcript);
    }

    fn draw_batching_coefficient<T: FieldTranscript<F>>(
        &mut self,
        transcript: &mut T,
    ) -> Result<F, VerificationError> {
        let value = self.clear.draw_batching_coefficient(transcript)?;
        let shifted = matches!(self.behavior, RecorderBehavior::ShiftCoefficient);
        Ok(value + F::from_raw(u128::from(shifted)))
    }

    fn absorb_round<T: FieldTranscript<F> + ProverTranscript>(
        &mut self,
        polynomial: &UnivariatePoly<F>,
        degree: usize,
        transcript: &mut T,
    ) -> Result<F, SumcheckError<F>> {
        self.absorb_round_with_encoding(polynomial, degree, BINARY_ROUND_ENCODING, transcript)
    }

    fn absorb_round_with_encoding<T>(
        &mut self,
        polynomial: &UnivariatePoly<F>,
        degree: usize,
        encoding: RoundEncoding,
        transcript: &mut T,
    ) -> Result<F, SumcheckError<F>>
    where
        T: FieldTranscript<F> + ProverTranscript,
    {
        match self.behavior {
            RecorderBehavior::SubmitNonce(nonce) => {
                return self.clear.replay_round(
                    polynomial,
                    degree,
                    encoding,
                    Some(nonce),
                    transcript,
                );
            }
            RecorderBehavior::OversizedNonce => {
                append_scheduled_round(transcript, &vec![F::zero(); degree]);
                let _ = transcript.check_submitted_public_grind(MAX_POW_BITS, Some(u64::MAX));
                return transcript.challenge().map_err(SumcheckError::from);
            }
            _ => {}
        }
        let value = self
            .clear
            .absorb_round_with_encoding(polynomial, degree, encoding, transcript)?;
        let shifted = matches!(self.behavior, RecorderBehavior::ShiftRoundChallenge);
        Ok(value + F::from_raw(u128::from(shifted)))
    }

    fn finish<T: FieldTranscript<F> + ProverTranscript>(
        self,
        outputs: &[F],
        transcript: &mut T,
    ) -> Result<RecordedSumcheck<F, Self::Proof>, SumcheckError<F>> {
        for output in outputs {
            if matches!(self.behavior, RecorderBehavior::NargOutput) {
                let bytes: [u8; 16] = output.encode().as_ref().try_into().unwrap();
                transcript.send(&bytes);
            } else {
                transcript.append(output);
            }
        }
        let recorded = self.clear.finish(&[], transcript)?;
        if let RecorderBehavior::CaptureNonce(nonce) = self.behavior {
            assert_eq!(recorded.proof.pow_nonces.len(), 1);
            nonce.set(recorded.proof.pow_nonces.first().copied());
        }
        Ok(recorded)
    }
}

impl ProveRounds<F> for TestMember<F> {
    fn num_rounds(&self) -> usize {
        self.rounds
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        let constant = bind.unwrap_or_default() + F::from_raw(round as u128 + 13);
        let top = F::from_raw(19);
        let coefficients = if self.degree == 1 {
            vec![constant, claim]
        } else {
            vec![constant, claim + top, F::zero(), top]
        };
        Ok(UnivariatePoly::new(coefficients))
    }

    fn finish_rounds(&mut self, _bind: F) -> Result<(), SumcheckError<F>> {
        Ok(())
    }
}

struct Messages {
    rounds: IntoIter<RoundMessage>,
    outputs: IntoIter<F>,
}

impl OpSink for Messages {
    fn round_message(
        &mut self,
        _round: u32,
        _inputs: ProducerInputs<'_>,
    ) -> Result<RoundMessage, Failure> {
        self.rounds.next().ok_or(Failure::Sink)
    }

    fn computed_field(&mut self, _slot: u32, _inputs: ProducerInputs<'_>) -> Result<F, Failure> {
        self.outputs.next().ok_or(Failure::Sink)
    }
}

fn check_run<R: SumcheckRecorder<F, Proof = CompressedSumcheckProof<F>>>(
    schedule: &Schedule,
    prelude: &BatchPrelude<F>,
    mut members: Vec<TestMember<F>>,
    mut recorder: R,
    mut direct: Tape,
    channels: ClaimChannels,
) {
    let mut members: Vec<&mut dyn ProveRounds<F>> = members
        .iter_mut()
        .map(|member| member as &mut dyn ProveRounds<F>)
        .collect();
    let proved = prove_batch(
        prelude,
        &mut members,
        &mut SequentialRounds,
        &mut recorder,
        &mut direct,
    )
    .unwrap();
    let outputs = proved.member_claims;
    let proof = recorder.finish(&outputs, &mut direct).unwrap().proof;

    let mut running_claim = prelude.claimed_sum;
    let mut rounds = Vec::new();
    for (compressed, &challenge) in proof.round_polynomials.iter().zip(&proved.challenges) {
        let polynomial = compressed.decompress(running_claim);
        let omitted = polynomial
            .coefficients()
            .get(1)
            .copied()
            .unwrap_or_default();
        rounds.push(RoundMessage {
            compressed: compressed.coeffs_except_linear_term().to_vec(),
            omitted,
        });
        running_claim = polynomial.evaluate(challenge);
    }
    assert_eq!(running_claim, proved.final_claim);
    let inputs = schedule.batch_claim().unwrap().inputs;
    let mut slots = vec![None; inputs.start as usize];
    let claims = prelude
        .members
        .iter()
        .map(|member| Some(member.input_claim));
    slots.extend(claims);
    slots.resize(schedule.slot_counts().0 as usize, None);
    let mut values = Values::new(slots, Vec::new());
    let mut messages = Messages {
        rounds: rounds.into_iter(),
        outputs: outputs.clone().into_iter(),
    };
    let mut scheduled = tape();
    let receipt = run_host(schedule, &mut scheduled, &mut values, &mut messages).unwrap();
    assert_eq!(receipt.records.computed, outputs);
    assert_eq!(
        receipt.records.nonces.len(),
        prelude.degree_schedule().num_rounds()
    );
    let mut cpu_nonces = proof.pow_nonces.into_iter();
    for (degree, nonce) in prelude
        .degree_schedule()
        .degrees()
        .zip(receipt.records.nonces)
    {
        let grinds = round_pow_bits::<F, Tape>(degree).unwrap() > 0;
        assert_eq!(nonce, grinds.then(|| cpu_nonces.next().unwrap()));
    }
    assert_eq!(cpu_nonces.next(), None);
    let coefficients = prelude.members.iter().map(|member| member.coefficient);
    assert!(receipt
        .records
        .squeezed
        .into_iter()
        .eq(coefficients.chain(proved.challenges)));
    let mut output_messages = 0;
    for op in schedule.ops() {
        if let Op::Absorb {
            channel, source, ..
        } = op
        {
            let expected = match source {
                FieldSource::Slots => channels.inputs,
                FieldSource::Computed => channels.outputs,
            };
            output_messages += usize::from(*source == FieldSource::Computed);
            assert_eq!(*channel, expected);
        }
    }
    let expected_messages = match channels.outputs {
        Channel::Private => usize::from(!outputs.is_empty()),
        Channel::Public => outputs.len(),
    };
    assert_eq!(output_messages, expected_messages);
    assert_eq!(scheduled.duplex_sponge_state, direct.duplex_sponge_state);
    assert_eq!(scheduled.narg_string(), direct.narg_string());
}

macro_rules! begin {
    ($batch:ident, $claims:expr, $challenges:expr) => {
        |recorder, transcript| {
            $batch
                .begin_batch($claims, $challenges, recorder, transcript)
                .map(|(prelude, _)| prelude)
        }
    };
}

macro_rules! check_batch {
    ($batch:ident, $inputs:expr, $challenges:expr, $shape:expr, $outputs:expr) => {{
        let widths = $batch.degree_schedule().unwrap();
        let members: Vec<_> = $shape.into_iter().flatten().cloned().collect();
        macro_rules! check_recorder {
            ($recorder:ty, $channels:expr) => {{
                let schedule = extract(
                    <$recorder>::default(),
                    $channels,
                    &widths,
                    $outputs,
                    begin!($batch, $inputs, $challenges),
                )
                .unwrap();
                let mut recorder = <$recorder>::default();
                let mut direct = tape();
                let (prelude, _) = $batch
                    .begin_batch($inputs, $challenges, &mut recorder, &mut direct)
                    .unwrap();
                check_run(
                    &schedule,
                    &prelude,
                    members.clone(),
                    recorder,
                    direct,
                    $channels,
                );
            }};
        }
        check_recorder!(ClearSumcheckRecorder<F>, CLEAR);
        check_recorder!(PublicOutputRecorder<'_>, PUBLIC_OUTPUTS);
    }};
}

fn mixed_fixture(
    cubic: bool,
    value: u128,
    gamma: u128,
) -> (MixedSumchecks<F>, MixedInputClaims<F>, MixedChallenges<F>) {
    let challenge = |raw| InstructionReadRafChallenges {
        gamma: F::from_raw(raw),
    };
    (
        MixedSumchecks {
            linear: TestMember::new(3, 1),
            cubic: cubic.then(|| TestMember::new(1, 3)),
        },
        MixedInputClaims {
            linear: inputs(value),
            cubic: cubic.then(|| inputs(value + 1)),
        },
        MixedChallenges {
            linear: challenge(gamma),
            cubic: cubic.then(|| challenge(gamma + 1)),
        },
    )
}

fn optional_fixture(
    member: Option<TestMember<F>>,
) -> (
    OptionalSumchecks<F>,
    OptionalInputClaims<F>,
    OptionalChallenges<F>,
) {
    let present = member.is_some();
    (
        OptionalSumchecks { member },
        OptionalInputClaims {
            member: present.then(|| inputs(1)),
        },
        OptionalChallenges {
            member: present.then(|| InstructionReadRafChallenges { gamma: F::one() }),
        },
    )
}

// keep: (d) Derive-generated batches, including a degree-256 round and its grind, replay to the clear and
// public-output prover transcripts.
#[test]
fn generated_batches_match_native_transcripts() {
    for present in [false, true] {
        let (batch, claims, challenges) = mixed_fixture(present, 7, 5);
        let members = [Some(&batch.linear), batch.cubic.as_ref()];
        let outputs = vec![F::zero(); members.iter().flatten().count()];
        check_batch!(batch, &claims, &challenges, members, &outputs);

        let (batch, claims, challenges) = optional_fixture(present.then(|| TestMember::new(0, 1)));
        let members = [batch.member.as_ref()];
        let outputs = if present {
            vec![F::zero()]
        } else {
            let fields = iter::empty::<(&str, &str)>();
            let claims =
                OptionalOutputClaims::deserialize(MapDeserializer::<_, ValueError>::new(fields))
                    .unwrap();
            batch.opening_values(&claims)
        };
        check_batch!(batch, &claims, &challenges, members, &outputs);
    }

    let (batch, claims, challenges) = optional_fixture(Some(TestMember::new(1, 256)));
    let members = [batch.member.as_ref()];
    check_batch!(batch, &claims, &challenges, members, &[F::zero()]);
}

// keep: (d) Submitting the searched nonce yields the same schedule and full transcript.
#[test]
fn submitted_nonce_matches_searched_nonce() {
    let (batch, claims, challenges) = optional_fixture(Some(TestMember::new(1, 3)));
    let degrees = batch.degree_schedule().unwrap();
    let recorder = |behavior| PublicOutputRecorder {
        behavior,
        ..Default::default()
    };
    let extract_with = |behavior| {
        extract(
            recorder(behavior),
            PUBLIC_OUTPUTS,
            &degrees,
            &[F::zero()],
            begin!(batch, &claims, &challenges),
        )
        .unwrap()
    };
    let nonce = Cell::new(None);
    let searched = extract_with(RecorderBehavior::CaptureNonce(&nonce));
    let submitted = extract_with(RecorderBehavior::SubmitNonce(nonce.take().unwrap()));
    assert_eq!(searched, submitted);

    let check = |behavior, schedule| {
        let mut direct = tape();
        let mut recorder = recorder(behavior);
        let (prelude, _) = batch
            .begin_batch(&claims, &challenges, &mut recorder, &mut direct)
            .unwrap();
        check_run(
            schedule,
            &prelude,
            batch.member.iter().cloned().collect(),
            recorder,
            direct,
            PUBLIC_OUTPUTS,
        );
    };
    check(RecorderBehavior::CaptureNonce(&nonce), &searched);
    check(
        RecorderBehavior::SubmitNonce(nonce.take().unwrap()),
        &submitted,
    );
}

// keep: (e) The nonce must fit the round's difficulty even when the observed wire widths match.
#[test]
fn oversized_submitted_nonce_is_rejected() {
    let (batch, claims, challenges) = optional_fixture(Some(TestMember::new(1, 3)));
    let result = extract(
        PublicOutputRecorder {
            behavior: RecorderBehavior::OversizedNonce,
            ..Default::default()
        },
        PUBLIC_OUTPUTS,
        &batch.degree_schedule().unwrap(),
        &[F::zero()],
        begin!(batch, &claims, &challenges),
    );
    assert_eq!(result.unwrap_err().kind, Failure::RecorderEffects);
}

// keep: (c) Claim, challenge and output values leave the extracted schedule invariant.
#[test]
fn schedule_ignores_placeholder_values() {
    let run = |value, gamma, output| {
        let (batch, claims, challenges) = mixed_fixture(true, value, gamma);
        extract(
            ClearSumcheckRecorder::<F>::new(),
            CLEAR,
            &batch.degree_schedule().unwrap(),
            &[F::from_raw(output); 2],
            begin!(batch, &claims, &challenges),
        )
        .unwrap()
    };
    assert_eq!(run(0, 0, 0), run(241, 129, 77));
}

fn reject(behavior: RecorderBehavior<'_>, direct_op: Option<TranscriptEffect>) -> Error {
    let (batch, claims, challenges) = mixed_fixture(false, 3, 4);
    extract(
        PublicOutputRecorder {
            behavior,
            ..Default::default()
        },
        PUBLIC_OUTPUTS,
        &batch.degree_schedule().unwrap(),
        &[F::one()],
        |recorder, transcript| {
            let (prelude, _) = batch.begin_batch(&claims, &challenges, recorder, transcript)?;
            match direct_op {
                Some(TranscriptEffect::Absorb) => transcript.append(&9_u64),
                Some(TranscriptEffect::Squeeze) => {
                    let _: F = transcript.challenge().unwrap();
                }
                Some(TranscriptEffect::Grind) => {
                    assert!(transcript.public_grind(1).unwrap().is_some());
                }
                None => {}
            }
            Ok::<_, VerifierError>(prelude)
        },
    )
    .unwrap_err()
}

// keep: (e) Extraction rejects transcript operations between the generated head and the round loop.
#[test]
fn direct_transcript_operations_are_rejected() {
    for operation in [
        TranscriptEffect::Absorb,
        TranscriptEffect::Squeeze,
        TranscriptEffect::Grind,
    ] {
        let failure = reject(RecorderBehavior::Public, Some(operation));
        assert_eq!(failure.op_index, 2);
        assert_eq!(failure.kind, Failure::Unrecorded(operation));
    }
}

// keep: (e) Extraction rejects NARG output and challenge transformations that S2 cannot reproduce.
#[test]
fn unsupported_recorder_effects_are_rejected() {
    for behavior in [
        RecorderBehavior::NargOutput,
        RecorderBehavior::ShiftCoefficient,
        RecorderBehavior::ShiftRoundChallenge,
    ] {
        assert_eq!(reject(behavior, None).kind, Failure::RecorderEffects);
    }
}

proptest! {
    // keep: (e) Extracting against inconsistent or oversized caller geometry produces a typed error.
    #[test]
    fn arbitrary_degree_geometry_returns_a_typed_result(
        rounds in prop_oneof![0..5usize, (isize::MAX as usize / size_of::<usize>() + 1)..=usize::MAX],
        degree in prop_oneof![Just(1usize), Just(256usize), Just(usize::MAX), 0..260usize, any::<usize>()],
    ) {
        let (batch, claims, challenges) = mixed_fixture(false, 3, 4);
        let result = extract(
            ClearSumcheckRecorder::<F>::new(),
            CLEAR,
            &DegreeSchedule::binary_uniform(rounds, degree),
            &[],
            begin!(batch, &claims, &challenges),
        );
        let failure = result.err().map(|error| error.kind);
        let expected = match (rounds, degree) {
            (rounds, _) if rounds > isize::MAX as usize / size_of::<usize>() => Some(Failure::SlotOverflow),
            (3, 1) => None,
            (0, _) => Some(Failure::BatchDegrees),
            (_, 0) => Some(Failure::ZeroDegree),
            (_, degree) if degree >= isize::MAX as usize / size_of::<F>() => Some(Failure::DegreeWidth),
            _ => Some(Failure::BatchDegrees),
        };
        prop_assert_eq!(failure, expected);
    }

    // keep: (e) Extraction rejects an unallocatable coefficient count even when the batch agrees.
    #[test]
    fn matching_unallocatable_degree_returns_width_error(
        degree in prop_oneof![Just(usize::MAX), (isize::MAX as usize / size_of::<F>())..=usize::MAX],
    ) {
        let degrees = DegreeSchedule::binary_uniform(1, degree);
        let (batch, claims, challenges) = optional_fixture(Some(TestMember::new(1, degree)));
        let result = extract(
            ClearSumcheckRecorder::<F>::new(),
            CLEAR,
            &degrees,
            &[F::zero()],
            begin!(batch, &claims, &challenges),
        );
        prop_assert_eq!(result.unwrap_err().kind, Failure::DegreeWidth);
    }
}
