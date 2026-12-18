use crate::prover::CpuBackend;
use crate::{gkr_schedule, Phase, ProveError, Shape, TranscriptPolicy, F128, GKR_DOMAIN};
use binary_jolt_transcript::schedule::{
    run_host_transcript, Channel, Failure, FieldPredicate, FieldSource, Op, OpSink, ProducerInputs,
    RoundEncoding, RoundForm, RoundMessage, ValueRange, Values,
};
use binary_jolt_transcript::LaneKeccak;
use jolt_field::Zero;
use jolt_transcript::ProverState;

const POLICY: TranscriptPolicy = TranscriptPolicy {
    label_prefix: Some(1),
    field_prefix: Some(2),
    grind_bits: |phase| match phase {
        Phase::InitialVector => 4,
        Phase::Product { .. } => 6,
        _ => 2,
    },
};

fn fields(start: u32, source: FieldSource) -> Op {
    Op::Absorb {
        channel: Channel::Public,
        values: ValueRange { start, len: 1 },
        source,
    }
}

// keep: (d) the builder retains the framed GKR prefix and the factored round wire.
#[test]
fn shapes_schedule_the_framed_product_and_round() {
    for (log, depth, segment_vars) in [(9, 12, 1), (10, 1, 5)] {
        let shape = Shape::new(log, depth).unwrap();
        let first = gkr_schedule(shape, POLICY).unwrap();
        let second = gkr_schedule(shape, POLICY).unwrap();
        let (first, second) = (first.schedule(), second.schedule());
        assert_eq!(first.slot_counts(), second.slot_counts());
        assert_eq!(first.ops(), second.ops());

        let initial = 27 + u32::try_from(log).unwrap();
        let claim = initial + segment_vars + 5;
        let product_point = claim + 1 + 47;
        let mut expected = vec![Op::AbsorbWord(1), Op::AbsorbBytes(GKR_DOMAIN)];
        expected
            .extend((0..27).flat_map(|slot| [Op::AbsorbWord(2), fields(slot, FieldSource::Slots)]));
        expected.extend([
            Op::Grind { bits: 4, nonce: 0 },
            Op::Squeeze {
                into: ValueRange {
                    start: initial,
                    len: segment_vars + 5,
                },
            },
        ]);
        expected.extend(
            (claim..product_point)
                .flat_map(|slot| [Op::AbsorbWord(2), fields(slot, FieldSource::Computed)]),
        );
        expected.extend([
            Op::Grind { bits: 6, nonce: 1 },
            Op::SqueezeFiltered {
                into: product_point,
                predicate: FieldPredicate::OutsideSubfield64,
                max_draws: 4,
            },
            Op::InitClaim {
                from: product_point + 1,
                source: FieldSource::Computed,
            },
            Op::AbsorbRound {
                round: 0,
                form: RoundForm::EqualityFactored { coordinate: 31 },
                encoding: RoundEncoding::PublicWords { prefix: 2 },
            },
            Op::Grind { bits: 2, nonce: 2 },
            Op::Squeeze {
                into: ValueRange {
                    start: product_point + 2,
                    len: 1,
                },
            },
            Op::Compute { task: 0 },
        ]);
        assert!(first.ops().starts_with(&expected));
        assert_eq!(
            first
                .ops()
                .iter()
                .filter(|op| matches!(op, Op::SqueezeFiltered { .. }))
                .count(),
            depth,
        );
    }
}

struct ShortRound;

impl OpSink for ShortRound {
    fn round_message(&mut self, _: u32, _: ProducerInputs<'_>) -> Result<RoundMessage, Failure> {
        Ok(RoundMessage {
            compressed: vec![F128::zero()],
            omitted: F128::zero(),
        })
    }

    fn computed_field(&mut self, _: u32, _: ProducerInputs<'_>) -> Result<F128, Failure> {
        Ok(F128::zero())
    }
}

// keep: (e) a factored GKR round with a missing coefficient rejects at its operation.
#[test]
fn factored_round_rejects_wrong_width_at_the_op() {
    let shape = Shape::new(9, 12).unwrap();
    let plan = gkr_schedule(shape, POLICY).unwrap();
    let schedule = plan.schedule();
    let op_index = schedule
        .ops()
        .iter()
        .position(|op| {
            matches!(
                op,
                Op::AbsorbRound {
                    form: RoundForm::EqualityFactored { .. },
                    ..
                }
            )
        })
        .unwrap();
    let (fields, _, _) = schedule.slot_counts();
    let mut values = Values::new(vec![Some(F128::zero()); fields as usize], vec![]);
    let mut transcript = ProverState::<LaneKeccak>::new(&[0x43; 32].into(), &47u64);
    let error =
        run_host_transcript(schedule, &mut transcript, &mut values, &mut ShortRound).unwrap_err();
    assert_eq!(error.kind, Failure::RoundWidth);
    assert_eq!(error.op_index, op_index);
}

// keep: (a) the builder handles the full admitted geometry and reports invalid policy values.
#[test]
fn schedule_admission_handles_geometry_and_difficulty_bounds() {
    for log in Shape::MIN_LOG_INSTANCES..=Shape::MAX_LOG_INSTANCES {
        for depth in 1..=24 {
            let Ok(shape) = Shape::new(log, depth) else {
                continue;
            };
            assert!(gkr_schedule(shape, POLICY).is_ok());
            let invalid = TranscriptPolicy {
                grind_bits: |_| u32::MAX,
                ..POLICY
            };
            let Err(error) = gkr_schedule(shape, invalid) else {
                panic!("maximum unsigned difficulty was accepted");
            };
            assert_eq!(error.kind, Failure::Difficulty);
        }
    }
}

// keep: (e) a witness for another depth rejects at the schedule boundary.
#[test]
fn scheduled_prove_rejects_mismatched_witness_shape() {
    let (witness, output) = super::setup(1, 1);
    let shape = Shape::new(witness.shape().n_log(), 12).unwrap();
    let plan = gkr_schedule(shape, POLICY).unwrap();
    let mut transcript = ProverState::<LaneKeccak>::new(&[0x43; 32].into(), &47u64);
    let Err(ProveError::Schedule(error)) = plan.prove(&mut transcript, &witness, &output) else {
        panic!("a mismatched witness was accepted");
    };
    assert_eq!(error.kind, Failure::TableShape);
    assert_eq!(error.op_index, 0);
}

// keep: (a) standalone proving returns the nonce the caller needs for verification.
#[test]
fn standalone_prove_returns_grind_receipts() {
    let (witness, output) = super::setup(1, 1);
    let policy = TranscriptPolicy {
        grind_bits: |phase| u32::from(matches!(phase, Phase::Product { .. })),
        ..POLICY
    };
    let transcript = || ProverState::<LaneKeccak>::new(&[0x43; 32].into(), &47u64);
    let (_, _, cpu) = crate::prove(&mut transcript(), &witness, &output, policy).unwrap();
    let mut backend = CpuBackend::new(&witness).unwrap();
    let (_, _, custom) =
        crate::prove_with_backend(&mut transcript(), &mut backend, &output, policy).unwrap();
    assert!(matches!(cpu.nonces.as_slice(), [Some(_)]));
    assert_eq!(custom.nonces, cpu.nonces);
}
