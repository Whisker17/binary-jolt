#![expect(clippy::unwrap_used, reason = "invalid parity fixtures fail the test")]

use binary_jolt_arith::integer::MOpcode;
use binary_jolt_integer::{Modulus, ProofPrime, Residue};
use binary_jolt_prover::bitz::piop::{prove, Witness};
use binary_jolt_transcript::schedule::{
    BatchClaim, Channel, EndState, Failure, FieldSource, Op, RoundEncoding, RoundForm,
    RoundMessage, Run, RunRecords, Schedule, ValueRange, Values,
};
use binary_jolt_verifier::bitz::piop::{self, IntegerLayout};
use binary_jolt_verifier::transcript::BinaryJoltTranscript;
use jolt_field::F128;
use jolt_transcript::{
    FieldTranscript, KeepChallenges, ScriptedTranscript, Transcript, TranscriptEvent,
    MAX_CHALLENGE_BYTES, RUNTIME_PRIME_WIDE_BYTES,
};

use super::{ScheduleError, SchedulePlan};
use crate::device::Shape;

const FRAME: u64 = 0x0123_4567_89ab_cdef;
const PRIMES: [u128; 2] = [(1 << 118) - 5, u128::MAX - 158];

fn seed() -> BinaryJoltTranscript {
    let mut tape = BinaryJoltTranscript::new_with_seed(&[9; 32].into(), &7u64, [0; 32]);
    let pos = EndState::capture(&tape).unwrap().absorb_pos;
    for _ in pos / 8..16 {
        tape.append(&31u64);
    }
    assert_eq!(EndState::capture(&tape).unwrap().absorb_pos, 128);
    tape
}

fn range(start: u32, len: usize) -> ValueRange {
    ValueRange {
        start,
        len: len.try_into().unwrap(),
    }
}

fn fixture(fq: &ProofPrime<'_>) -> (Schedule, Values, Run) {
    let mut tape = ScriptedTranscript::scripted_by(seed(), KeepChallenges);
    let _: Vec<Residue<'_>> = tape.challenge_vector(9).unwrap();
    tape.append(&FRAME);

    let mut witness = Witness::default();
    *witness.records.get_mut(MOpcode::MUL as usize).unwrap() = vec![MOpcode::MUL.encode(0, 0); 2];
    let layout = IntegerLayout::new(&witness.counts()).unwrap();
    let pool = fq.lease_pool(1).unwrap();
    let proved = prove(fq, &pool, &layout, &witness, &mut tape).unwrap();
    let mut verifier = seed();
    let _: Vec<Residue<'_>> = verifier.challenge_vector(9).unwrap();
    verifier.append(&FRAME);
    let query = piop::verify(fq, &layout, &proved.proof, &mut verifier).unwrap();
    assert_eq!(query.point, proved.query.point);
    assert_eq!(query.value, fq.zero());

    let zero = F128::from_raw(0);
    let mut builder = Schedule::builder(16, 0, tape.grinds().len().try_into().unwrap());
    let mut grinds = tape.grinds().iter().enumerate();
    let mut grind = || {
        let (i, g) = grinds.next().unwrap();
        Op::Grind {
            bits: g.bits,
            nonce: i.try_into().unwrap(),
        }
    };
    let squeeze = |len| Op::Squeeze {
        into: range(4, len),
    };
    let absorb = |len| Op::Absorb {
        channel: Channel::Public,
        values: range(0, len),
        source: FieldSource::Slots,
    };
    builder.push(squeeze(9)).unwrap();
    builder.push(Op::AbsorbWord(FRAME)).unwrap();
    let mut rounds = Vec::new();
    let e = layout.equation_slots();
    let m = layout.log_slots();
    for (outer, len, wire) in [
        (true, m + e - 1, &proved.proof.outer),
        (false, 3 * e, &proved.proof.inner),
    ] {
        builder.push(grind()).unwrap();
        builder.push(squeeze(len)).unwrap();
        for (i, &coefficients) in wire.rounds.iter().enumerate() {
            assert_eq!(coefficients, [0, 0]);
            let round = i.try_into().unwrap();
            let form = if outer {
                RoundForm::EqualityFactored {
                    coordinate: 4 + round,
                }
            } else {
                RoundForm::Plain { degree: 2 }
            };
            builder
                .push(Op::AbsorbRound {
                    round,
                    form,
                    encoding: RoundEncoding::Private,
                })
                .unwrap();
            builder.push(grind()).unwrap();
            builder.push(Op::Squeeze { into: range(15, 1) }).unwrap();
            rounds.push(RoundMessage {
                compressed: vec![zero; 2],
                omitted: zero,
            });
        }
        builder.push(absorb(if outer { 3 * e } else { 1 })).unwrap();
    }
    assert!(grinds.next().is_none());
    assert!(proved.proof.claims.iter().all(|&value| value == 0));
    let squeezed = tape
        .events()
        .iter()
        .filter_map(|event| match event {
            TranscriptEvent::Challenges(draws) => Some(draws),
            _ => None,
        })
        .flatten()
        .map(|&draw| F128::from_raw(fq.to_canonical(draw)))
        .collect();
    let slot = range(0, 1);
    let schedule = builder
        .build(Some(BatchClaim {
            inputs: slot,
            coefficients: slot,
        }))
        .unwrap();
    let run = Run {
        records: RunRecords {
            rounds,
            nonces: tape.grinds().iter().map(|g| g.nonce).collect(),
            squeezed,
            words: vec![FRAME],
            ..RunRecords::default()
        },
        end_state: EndState::capture(tape.inner()).unwrap(),
    };
    assert_eq!(run.end_state, EndState::capture(&verifier).unwrap());
    (schedule, Values::new([Some(zero); 16], vec![]), run)
}

// keep: (d) replay agrees with CPU BitZ and rejects reordered wide draws
#[test]
fn m_bitz_fq_replay_matches_cpu() {
    for q in PRIMES {
        let modulus = Modulus::new(q).unwrap();
        modulus
            .with_lease(|fq| {
                let (schedule, values, expected) = fixture(&fq);
                let plan =
                    SchedulePlan::new_fq(&mut Shape::new(0, 1, Vec::new()), schedule, modulus)
                        .unwrap();
                plan.replay_fq(
                    &mut seed(),
                    &fq,
                    &values,
                    &expected.records,
                    &expected,
                    None,
                )
                .unwrap();

                let mut run = expected.clone();
                run.records.squeezed.swap(3, 4);
                assert!(matches!(
                    plan.replay_fq(&mut seed(), &fq, &values, &expected.records, &run, None),
                    Err(ScheduleError::Op {
                        op_index: 0,
                        kind: Failure::Squeeze
                    })
                ));
            })
            .unwrap();
    }
}

// keep: (e) a vector above the native Fq codec cap fails during lowering
#[test]
fn fq_lowering_rejects_oversized_vector() {
    let limit = MAX_CHALLENGE_BYTES / RUNTIME_PRIME_WIDE_BYTES;
    let into = range(0, limit + 1);
    let mut builder = Schedule::builder(into.len, 0, 0);
    builder.push(Op::Squeeze { into }).unwrap();
    let result = SchedulePlan::new_fq(
        &mut Shape::new(0, 1, Vec::new()),
        builder.build(None).unwrap(),
        Modulus::new(PRIMES[0]).unwrap(),
    );
    assert!(matches!(
        result,
        Err(ScheduleError::Op {
            op_index: 0,
            kind: Failure::Challenge
        })
    ));
}

#[cfg(feature = "cuda")]
mod device {
    use super::*;
    use crate::device::ffi::{cuda_memcpy_async, cuda_memset_async, SUCCESS};
    use crate::device::schedule::{Producer, ProducerStep, TailMode};
    use crate::device::{Device, DeviceTable};

    struct ZeroRounds<'a>(&'a DeviceTable<F128>);

    impl Producer for ZeroRounds<'_> {
        fn inputs(&self) -> &[&DeviceTable<F128>] {
            std::slice::from_ref(&self.0)
        }

        fn enqueue(&self, step: ProducerStep<'_>) -> Result<(i32, u8), Failure> {
            let (dst, stream) = step.destination();
            let (draw, _, _) = step.scalar(step.challenge(0).ok_or(Failure::UnsetValue)?)?;
            let echo = step.input(self.0)?.cast_mut();
            const DEVICE_TO_DEVICE: i32 = 3;
            // SAFETY: both leased slots hold one 16-byte field on this stream.
            let status = unsafe { cuda_memcpy_async(echo, draw, 16, DEVICE_TO_DEVICE, stream) };
            if status != SUCCESS {
                return Ok((status, 2));
            }
            // SAFETY: round staging holds two compressed coefficients and the omitted term.
            let status = unsafe { cuda_memset_async(dst, 0, 48, stream) };
            Ok((status, 2))
        }
    }

    // keep: (d) the captured BitZ batch returns the CPU's wide draws, wire words, nonces and state
    #[test]
    #[ignore = "requires an NVIDIA device"]
    fn native_m_bitz_fq_schedule_matches_cpu() {
        for q in PRIMES {
            let modulus = Modulus::new(q).unwrap();
            modulus
                .with_lease(|fq| {
                    let (schedule, values, expected) = fixture(&fq);
                    let mut shape = Shape::new(0, 1, Vec::new());
                    let echo = shape.table(1, 0..=0).unwrap();
                    let plan = SchedulePlan::new_fq(&mut shape, schedule, modulus).unwrap();
                    let device = Device::new(0, &shape).unwrap();
                    let ctx = device.begin().unwrap();
                    let echo = ctx.reserve(echo, 1).unwrap();
                    let producer = ZeroRounds(&echo);
                    let prepared = plan.prepare(&ctx).unwrap();
                    assert_eq!(prepared.launches(&producer, TailMode::Auto).unwrap(), 1);
                    let start = EndState::capture(&seed()).unwrap();
                    let run = prepared
                        .run(&start, &values, &producer, TailMode::Auto)
                        .unwrap();
                    assert_eq!(run, expected);
                    let first = expected.records.squeezed.first().unwrap().to_raw();
                    let montgomery = fq.mul(fq.from_canonical(first).unwrap(), fq.radix());
                    assert_eq!(
                        echo.to_host().unwrap(),
                        [F128::from_raw(fq.to_canonical(montgomery))]
                    );
                })
                .unwrap();
        }
    }
}
