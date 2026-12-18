use std::{cmp::Ordering, iter, vec::IntoIter};

use jolt_field::{One, Zero, F128};
use jolt_poly::UnivariatePoly;
use jolt_transcript::{
    protocol_tag, FieldTranscript, KeepChallenges, PrivateChannel, ProverState, ProverTranscript,
    ScriptedTranscript, Transcript, VerifierState,
};
use proptest::prelude::*;

use super::*;
use crate::{sumcheck::append_scheduled_round, LaneKeccak};

pub(super) type Tape = ProverState<LaneKeccak>;

pub(super) fn tape() -> Tape {
    Tape::new(&[0x37; 32].into(), &71u64)
}

fn scripted() -> ScriptedTranscript<Tape, F128, KeepChallenges> {
    ScriptedTranscript::scripted_by(tape(), KeepChallenges)
}

fn field_tape() -> ScriptedTranscript<VerifierState<'static, LaneKeccak>, F128, KeepChallenges> {
    ScriptedTranscript::scripted_by(
        VerifierState::new(&[0x37; 32].into(), &71u64, &[]),
        KeepChallenges,
    )
}

pub(super) const fn range(start: u32, len: u32) -> ValueRange {
    ValueRange { start, len }
}

pub(super) const INPUT: ValueRange = range(0, 1);
pub(super) const COEFFICIENT: ValueRange = range(1, 1);
pub(super) const CLAIM: BatchClaim = BatchClaim {
    inputs: INPUT,
    coefficients: COEFFICIENT,
};
const EMPTY_CLAIM: BatchClaim = BatchClaim {
    inputs: range(0, 0),
    coefficients: range(0, 0),
};

/// Builds a schedule with the given numbers of value, digest and nonce slots.
pub(super) fn schedule(
    [values, digests, nonces]: [u32; 3],
    claim: Option<BatchClaim>,
    ops: impl IntoIterator<Item = Op>,
) -> Schedule {
    let mut builder = Schedule::builder(values, digests, nonces);
    for op in ops {
        builder.push(op).unwrap();
    }
    builder.build(claim).unwrap()
}

pub(super) const fn absorb(channel: Channel, values: ValueRange, source: FieldSource) -> Op {
    Op::Absorb {
        channel,
        values,
        source,
    }
}

pub(super) const fn private_round(round: u32, degree: usize) -> Op {
    Op::AbsorbRound {
        round,
        form: RoundForm::Plain { degree },
        encoding: RoundEncoding::Private,
    }
}

pub(super) const fn squeeze(start: u32) -> Op {
    Op::Squeeze {
        into: range(start, 1),
    }
}

pub(super) struct Messages(IntoIter<RoundMessage>);

impl OpSink for Messages {
    fn round_message(&mut self, _: u32, _: ProducerInputs<'_>) -> Result<RoundMessage, Failure> {
        self.0.next().ok_or(Failure::Sink)
    }
}

pub(super) fn messages(messages: Vec<RoundMessage>) -> Messages {
    Messages(messages.into_iter())
}

pub(super) fn no_messages() -> Messages {
    messages(Vec::new())
}

pub(super) fn no_computed(_: u32, _: ProducerInputs<'_>) -> Result<F128, Failure> {
    Err(Failure::UnsetValue)
}

// keep: (a) The commit schedule uses the same draws and absorbs with only a field transcript.
#[test]
fn field_host_matches_native_commit() {
    let schedule = schedule(
        [3, 1, 0],
        None,
        [
            Op::AbsorbDigest { digest: 0 },
            Op::Squeeze { into: range(0, 2) },
            absorb(Channel::Private, range(2, 1), FieldSource::Slots),
        ],
    );
    let mut values = Values::new([None, None, Some(F128::one())], vec![[0x91; 32]]);
    let mut native_values = values.clone();
    let mut native = scripted();
    let mut field = field_tape();
    let mut sink = no_messages();
    let run = run_host(&schedule, &mut native, &mut native_values, &mut sink).unwrap();
    let (records, reduced) = run_host_field(&schedule, &mut field, &mut values, &mut sink).unwrap();
    assert_eq!(field.events(), native.events());
    assert_eq!(values, native_values);
    assert_eq!(records, run.records);
    assert_eq!(reduced, None);
}

fn nonce_schedule(bits: u32) -> Schedule {
    schedule(
        [1, 0, 1],
        None,
        [Op::AbsorbWord(17), Op::Grind { bits, nonce: 0 }, squeeze(0)],
    )
}

struct NonceSink<F>(F);

impl<F: FnMut(usize, u32, &PreparedPow) -> Result<Option<u64>, Failure>> OpSink for NonceSink<F> {
    fn round_message(&mut self, _: u32, _: ProducerInputs<'_>) -> Result<RoundMessage, Failure> {
        Err(Failure::Sink)
    }

    fn grind_nonce(
        &mut self,
        op_index: usize,
        bits: u32,
        pow: &PreparedPow,
    ) -> Result<Option<u64>, Failure> {
        (self.0)(op_index, bits, pow)
    }
}

fn run_nonce(
    bits: u32,
    transcript: &mut ScriptedTranscript<Tape, F128, KeepChallenges>,
    sink: &mut dyn OpSink,
) -> Result<Run, Error> {
    let mut values = Values::new([None], vec![]);
    run_host(&nonce_schedule(bits), transcript, &mut values, sink)
}

// keep: (d) A supplied least nonce gives the same receipt and live effects as host search, and zero
// difficulty records no nonce and never asks the producer.
#[test]
fn native_host_records_supplied_nonce_like_host_search() {
    for bits in [0, 3] {
        let (mut searched, mut supplied) = (scripted(), scripted());
        let reference = run_nonce(bits, &mut searched, &mut no_messages()).unwrap();
        let mut calls = 0;
        let mut sink = NonceSink(|index, op_bits, pow: &PreparedPow| {
            calls += 1;
            assert_eq!((index, op_bits), (1, bits));
            pow.search(bits).map_err(|_| Failure::Sink)
        });
        let run = run_nonce(bits, &mut supplied, &mut sink).unwrap();
        assert_eq!(calls, u32::from(bits != 0), "{bits} bits");
        assert_eq!(run.records.nonces.len(), 1, "{bits} bits");
        assert_eq!(run.records.nonces[0].is_some(), bits != 0, "{bits} bits");
        assert_eq!(run, reference, "{bits} bits");
        assert_eq!(supplied.events(), searched.events(), "{bits} bits");
    }
}

// keep: (e) An in-range nonce that fails its check is rejected at the grind.
#[test]
fn native_host_rejects_invalid_supplied_nonce() {
    let mut sink = NonceSink(|_, bits, pow: &PreparedPow| {
        let nonce = (0..8)
            .find(|&nonce| pow.check_word(nonce).trailing_zeros() < bits)
            .unwrap();
        Ok(Some(nonce))
    });
    assert_eq!(
        run_nonce(3, &mut scripted(), &mut sink),
        Err(Error::new(1, Failure::Nonce)),
    );
}

// keep: (a) A native search producer failure stops at the grind without a fallback search.
#[test]
fn native_host_propagates_nonce_producer_error() {
    let mut stopped = scripted();
    let mut prefix = scripted();
    prefix.append(&17u64);
    let mut sink = NonceSink(|_, _, _: &PreparedPow| Err(Failure::Sink));
    assert_eq!(
        run_nonce(3, &mut stopped, &mut sink),
        Err(Error::new(1, Failure::Sink)),
    );
    assert_eq!(stopped.events(), prefix.events());
    assert!(run_host_transcript(
        &nonce_schedule(3),
        &mut tape(),
        &mut Values::new([None], vec![]),
        &mut sink
    )
    .is_ok());
}

proptest! {
    // keep: (a) The field-only runner rejects the first grind, including zero difficulty, before any effects.
    #[test]
    fn field_host_rejects_grind_before_effects(
        prefix in 1..9usize,
        bits in prop_oneof![Just(0), 0..=MAX_POW_BITS],
    ) {
        let ops = iter::repeat_n(squeeze(0), prefix)
            .chain([bits, 1].map(|bits| Op::Grind { bits, nonce: 0 }));
        let schedule = schedule([1, 0, 1], None, ops);
        let mut field = field_tape();
        let mut values = Values::new([None], vec![]);
        prop_assert_eq!(
            run_host_field(&schedule, &mut field, &mut values, &mut no_messages()),
            Err(Error::new(prefix, Failure::GrindUnavailable)),
        );
        prop_assert!(field.events().is_empty());
        prop_assert_eq!(values.read_field(0), Err(Failure::UnsetValue));
    }

    // keep: (d) Each scheduled operation has the same sponge effect as its direct calls.
    #[test]
    fn random_operations_match_direct_calls(
        steps in prop::collection::vec((0..8u8, any::<u128>(), 0..13u32, 0..=32u32), 1..20),
    ) {
        let mut builder = Schedule::builder(17, 1, 1);
        let mut direct = tape();
        let input = F128::from_raw(0xdead_beef);
        let mut values = Values::new([Some(input)].into_iter().chain([None; 16]), vec![[0x91; 32]]);
        let mut messages = Vec::new();
        let mut proof_fields = Vec::new();
        let mut expected = Vec::new();
        let mut claim = F128::zero();
        let mut has_rounds = false;
        for (kind, raw, count, bits) in steps {
            let mut round_constant = None;
            match kind {
                0 => {
                    const A: [u8; TAG_BYTES] = protocol_tag(b"batch/a.v1");
                    const B: [u8; TAG_BYTES] = protocol_tag(b"batch/b.v1");
                    let label = if raw & 1 == 0 {
                        &A
                    } else {
                        &B
                    };
                    builder.push(Op::Label(label)).unwrap();
                    direct.append(label);
                }
                1 => {
                    builder.push(absorb(Channel::Private, range(0, count % 2), FieldSource::Slots)).unwrap();
                    direct.append_private(&[input][..(count % 2) as usize]);
                }
                2 => {
                    builder.push(absorb(Channel::Public, INPUT, FieldSource::Slots)).unwrap();
                    direct.append(&input);
                }
                3 => {
                    builder.push(Op::AbsorbDigest { digest: 0 }).unwrap();
                    direct.append(&values.read_digest(0).unwrap());
                }
                4 => {
                    builder.push(Op::Grind { bits: bits % 4, nonce: 0 }).unwrap();
                    let _nonce = direct.public_grind(bits % 4).unwrap();
                }
                5 => {
                    builder.push(Op::Squeeze { into: range(2, count) }).unwrap();
                    for _ in 0..count {
                        expected.push(direct.challenge().unwrap());
                    }
                }
                6 => {
                    builder.push(Op::SqueezeIndices { count, bits, into: 2 }).unwrap();
                    let mut bytes = Vec::new();
                    for _ in 0..count.div_ceil(4) {
                        let challenge: F128 = direct.challenge().unwrap();
                        bytes.extend(challenge.to_raw().to_le_bytes());
                    }
                    let mask = (1u64 << bits) - 1;
                    expected.extend(bytes.as_chunks::<4>().0.iter().take(count as usize).map(|word| {
                        F128::from_raw(u128::from(u64::from(u32::from_le_bytes(*word)) & mask))
                    }));
                }
                _ => {
                    builder.push(private_round(0, 1)).unwrap();
                    let constant = F128::from_raw(raw);
                    let compressed = vec![constant];
                    append_scheduled_round(&mut direct, &compressed);
                    proof_fields.push(constant);
                    messages.push(RoundMessage { compressed, omitted: claim });
                    has_rounds = true;
                    round_constant = Some(constant);
                }
            }
            builder.push(squeeze(16)).unwrap();
            let probe = direct.challenge().unwrap();
            expected.push(probe);
            if let Some(constant) = round_constant {
                claim = UnivariatePoly::new(vec![constant, claim]).evaluate(probe);
            }
        }
        let schedule = builder.build(has_rounds.then_some(EMPTY_CLAIM)).unwrap();
        let mut replay_values = values.clone();
        let run = run_host(&schedule, &mut tape(), &mut values, &mut Messages(messages.into_iter())).unwrap();
        prop_assert_eq!(&run.records.squeezed, &expected);
        let reduced = replay(&schedule, &mut tape(), &mut replay_values, &run, &proof_fields, no_computed).unwrap();
        prop_assert_eq!(reduced.is_some(), has_rounds);
        prop_assert_eq!(replay_values, values);
    }

    // keep: (e) Arbitrary count, origin and width inputs return a typed result.
    #[test]
    fn arbitrary_geometry_is_checked(
        start in prop_oneof![any::<u32>(), Just(u32::MAX)],
        len in prop_oneof![any::<u32>(), Just(0)], slots in any::<u32>(),
        width in prop_oneof![any::<u32>(), 0..=MAX_POW_BITS + 1],
        degree in prop_oneof![Just(0usize), any::<usize>()],
        proof_len in prop_oneof![Just(2), 0..32usize],
    ) {
        let mut builder = Schedule::builder(slots, slots, slots);
        let extent_fits = u64::from(start) + u64::from(len) <= u64::from(slots);
        let fits = start < slots;
        for (op, expected) in [
            (absorb(Channel::Public, range(start, len), FieldSource::Slots), extent_fits),
            (Op::RestartClaim { from: start }, fits),
            (Op::InitClaim { from: start, source: FieldSource::Computed }, fits),
            (Op::Squeeze { into: range(start, len) }, extent_fits),
            (Op::SqueezeFiltered {
                into: start, predicate: FieldPredicate::OutsideSubfield64, max_draws: len
            }, fits && len != 0),
            (Op::SqueezeIndices { count: len, bits: width, into: start }, extent_fits && width <= u32::BITS),
            (Op::AbsorbDigest { digest: start }, fits),
            (Op::Grind { nonce: start, bits: width }, fits && width <= MAX_POW_BITS),
            (private_round(start, degree), degree != 0),
            (Op::AbsorbRound {
                round: start, form: RoundForm::EqualityFactored { coordinate: start },
                encoding: RoundEncoding::PublicWords { prefix: 2 }
            }, fits),
        ] {
            prop_assert_eq!(builder.push(op).is_ok(), expected);
        }
        let _result = builder.build(Some(BatchClaim { inputs: range(start, len), coefficients: range(0, len) }));
        let values = Values::new([Some(F128::zero()); 2], Vec::new());
        prop_assert_eq!(values.read(range(start, len)).is_ok(), u64::from(start) + u64::from(len) <= 2);

        let mut transcript = tape();
        let bytes = [0u8; 7];
        let width = (width % 8) as usize;
        transcript.public_message_as(&bytes, |bytes| &bytes[..width]);
        let empty = schedule([0; 3], None, []);
        let result = run_host(&empty, &mut transcript, &mut Values::new([], vec![]), &mut no_messages());
        let expected = if width == 0 { Ok(()) } else { Err(Error::new(0, Failure::SnapshotAlignment)) };
        prop_assert_eq!(result.map(|_| ()), expected);
        if width != 0 {
            let result = run_host(
                &nonce_schedule(3), &mut transcript, &mut Values::new([None], vec![]),
                &mut NonceSink(|_, _, _: &PreparedPow| Err(Failure::Sink)),
            );
            prop_assert_eq!(result, Err(Error::new(1, Failure::SnapshotAlignment)));
        }

        let schedule = schedule([2, 0, 0], None, [
            Op::InitClaim { from: 0, source: FieldSource::Slots },
            Op::AbsorbRound {
                round: 0, form: RoundForm::EqualityFactored { coordinate: 0 }, encoding: RoundEncoding::Private,
            },
            squeeze(1),
        ]);
        let zero = F128::zero();
        let initial = Values::new([Some(zero), None], vec![]);
        let message = RoundMessage { compressed: vec![zero; 2], omitted: zero };
        let run = run_host(&schedule, &mut tape(), &mut initial.clone(), &mut messages(vec![message])).unwrap();
        let result = replay(&schedule, &mut tape(), &mut initial.clone(), &run, &vec![zero; proof_len], no_computed);
        let expected = match proof_len.cmp(&2) {
            Ordering::Less => Err(Mismatch(Error::new(1, Failure::MissingRecord))),
            Ordering::Equal => Ok(()),
            Ordering::Greater => Err(Mismatch(Error::new(3, Failure::ExtraRecord))),
        };
        prop_assert_eq!(result.map(|_| ()), expected);
    }

    // keep: (e) A round that cannot fit a host vector returns a typed error.
    #[test]
    fn oversized_host_round_returns_width_error(
        degree in (isize::MAX as usize / size_of::<F128>() + 1)..=usize::MAX,
    ) {
        let schedule = schedule([1, 0, 0], Some(EMPTY_CLAIM), [private_round(0, degree), squeeze(0)]);
        let message = RoundMessage { compressed: Vec::new(), omitted: F128::zero() };
        let result = run_host(
            &schedule,
            &mut tape(),
            &mut Values::new([None], Vec::new()),
            &mut messages(vec![message]),
        );
        prop_assert_eq!(result, Err(Error::new(0, Failure::DegreeWidth)));
    }
}

// keep: (e) Malformed claim and round layouts fail before either executor can use them.
#[test]
fn builder_rejects_invalid_round_layouts() {
    let round = private_round(0, 2);
    let restart = Op::RestartClaim { from: 0 };
    let init = Op::InitClaim {
        from: 0,
        source: FieldSource::Computed,
    };
    let wide_squeeze = Op::Squeeze { into: range(0, 2) };
    let inputs = |inputs| Some(BatchClaim { inputs, ..CLAIM });
    for (ops, initial, op, failure) in [
        (&[round, squeeze(0)][..], None, 0, Failure::ClaimShape),
        (
            &[round, squeeze(0)],
            inputs(range(0, 0)),
            0,
            Failure::ClaimShape,
        ),
        (
            &[round, squeeze(0)],
            inputs(range(2, 1)),
            0,
            Failure::ValueRange(range(2, 1)),
        ),
        (
            &[round, round, squeeze(0)],
            Some(CLAIM),
            1,
            Failure::RoundChallenge,
        ),
        (
            &[restart, round, squeeze(0)],
            Some(CLAIM),
            0,
            Failure::ClaimRestart,
        ),
        (
            &[round, restart, squeeze(0)],
            Some(CLAIM),
            1,
            Failure::ClaimRestart,
        ),
        (
            &[round, init, squeeze(0)],
            Some(CLAIM),
            1,
            Failure::RoundChallenge,
        ),
        (
            &[round, wide_squeeze],
            Some(CLAIM),
            1,
            Failure::RoundChallenge,
        ),
        (&[round], Some(CLAIM), 0, Failure::RoundChallenge),
    ] {
        let mut builder = Schedule::builder(2, 0, 0);
        for &op in ops {
            builder.push(op).unwrap();
        }
        assert_eq!(
            builder.build(initial).unwrap_err(),
            Error::new(op, failure),
            "{ops:?} from {initial:?}"
        );
    }
}

// keep: (e) The host rejects mismatched input tables, over-width messages from a round producer, and
// absorbs of unset or uncomputed fields, which it never replaces with zero.
#[test]
fn host_rejects_malformed_inputs() {
    let round = schedule([3, 0, 0], Some(CLAIM), [private_round(0, 2), squeeze(2)]);
    let one = Some(F128::one());
    let wide = RoundMessage {
        compressed: vec![F128::one(); 3],
        omitted: F128::zero(),
    };
    let unset = |source| schedule([1, 0, 0], None, [absorb(Channel::Private, INPUT, source)]);
    for (schedule, slots, message, failure) in [
        (
            round.clone(),
            vec![one, one, None],
            vec![wide],
            Failure::RoundWidth,
        ),
        (round, vec![], vec![], Failure::TableShape),
        (
            unset(FieldSource::Slots),
            vec![None],
            vec![],
            Failure::UnsetValue,
        ),
        (
            unset(FieldSource::Computed),
            vec![None],
            vec![],
            Failure::UnsetValue,
        ),
    ] {
        let initial = Values::new(slots, vec![]);
        let mut values = initial.clone();
        assert_eq!(
            run_host(&schedule, &mut tape(), &mut values, &mut messages(message)),
            Err(Error::new(0, failure)),
            "{schedule:?}"
        );
        assert_eq!(values, initial, "{schedule:?}");
    }
}

// keep: (a) A scheduled producer can use earlier draws even after their slot is reused.
#[test]
fn producer_receives_prior_draws_after_slot_reuse() {
    struct Gather([F128; 2]);

    impl OpSink for Gather {
        fn round_message(
            &mut self,
            _: u32,
            _: ProducerInputs<'_>,
        ) -> Result<RoundMessage, Failure> {
            Err(Failure::Sink)
        }

        fn compute(&mut self, task: u32, inputs: ProducerInputs<'_>) -> Result<(), Failure> {
            if task == 17
                && inputs.recorded.squeezed == self.0
                && inputs.values.read_field(0)? == self.0[1]
            {
                Ok(())
            } else {
                Err(Failure::Sink)
            }
        }
    }

    let mut direct = tape();
    let expected = [direct.challenge().unwrap(), direct.challenge().unwrap()];
    let schedule = schedule(
        [1, 0, 0],
        None,
        [squeeze(0), squeeze(0), Op::Compute { task: 17 }],
    );
    let mut values = Values::new([None], vec![]);
    let run = run_host(&schedule, &mut tape(), &mut values, &mut Gather(expected)).unwrap();
    assert_eq!(run.records.squeezed, expected);
    assert_eq!(
        run_host(&schedule, &mut tape(), &mut values, &mut no_messages()),
        Err(Error::new(2, Failure::Sink))
    );
}
