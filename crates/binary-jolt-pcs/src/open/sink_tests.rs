#![expect(clippy::unwrap_used, reason = "tests use admitted opening fixtures")]

use super::*;
use binary_jolt_transcript::schedule::{replay, Mismatch, Op};
use binary_jolt_verifier::{
    commitment::{BitsGeometry, StaticGeometry},
    snapshot::SnapshotIdentity,
    transcript::{recorded_fixture, BinaryJoltTranscript},
    whir::{
        join_schedule::Selection,
        params::{OpeningParameters, Queries},
    },
};

// keep: (d) affine round boundaries preserve host values, proof nonces and the public sponge
#[test]
fn segmented_snapshot_schedule_preserves_opening_and_transcript() {
    let geometry = BitsGeometry { log_rows: 12 };
    let rows = Arc::from(vec![[17, 29, 43, 71]; 1 << geometry.log_rows]);
    let mut commit: BinaryJoltTranscript = SnapshotIdentity::commit_session(14).unwrap();
    let (_, state) = crate::commit::commit_snapshot(geometry, &rows, &mut commit).unwrap();
    let schedule = state.core.context.schedule();
    let program = Program::snapshot(schedule).unwrap();
    assert_eq!(
        program
            .windows
            .iter()
            .filter(|window| window.kind == WindowKind::Level(FoldForm::Affine))
            .count(),
        1
    );
    assert!(matches!(
        program.windows.last().map(|window| window.kind),
        Some(WindowKind::Closing)
    ));
    let points = [7, 19].map(|start| {
        (0..schedule.mu())
            .map(|i| F128::from_raw(start + i as u128))
            .collect::<Vec<_>>()
    });
    let prove = |segment| {
        let tree = &state.tree;
        let oracle = Current::Host(Oracle {
            values: OracleValues::Shared(state.codeword.as_deref().unwrap()),
            tree: OracleTree::Shared(tree),
        });
        let source = Source {
            context: state.core.context.clone(),
            suite: state.core.suite,
            oracle,
            bridge: Bridge::Snapshot {
                rows: OpeningRows::Borrowed(&rows),
                points: points.clone(),
                samples: state.core.sample_points.clone(),
            },
        };
        let mut observer = |_| {};
        let mut sink = Sink::new(HostEngine::host(), &mut observer, source);
        let mut transcript = recorded_fixture(b"whir-segmented");
        let native = transcript.integer_prover_transcript();
        if segment {
            let (slots, digests, _) = program.schedule().unwrap().slot_counts();
            let mut values = Values::with_digest_slots(
                std::iter::repeat_n(None, slots as usize),
                vec![None; digests as usize],
            );
            sink.tasks = &program.tasks;
            sink.grinds = &program.grinds;
            sink.run_batched(&program, native, &mut values, None)
                .unwrap();
        } else {
            sink.run(&program, native).unwrap();
        }
        (sink.single().unwrap(), EndState::capture(native).unwrap())
    };
    assert_eq!(prove(false), prove(true));
}

// keep: (a) opening builders admit every checked geometry and reject invalid entrance counts
#[test]
fn opening_builders_use_checked_geometry_and_options() {
    let static_geometry = StaticGeometry::new(2, 2).unwrap();
    let static_schedule = Schedule::static_opening(static_geometry).unwrap();
    for image in [false, true] {
        let _ = static_open_schedule(&static_schedule, image).unwrap();
    }
    for log_rows in 1..=32 {
        let schedule = Schedule::new(BitsGeometry { log_rows }).unwrap();
        let _ = open_schedule(&schedule).unwrap();
    }
    let geometry = BitsGeometry { log_rows: 6 };
    let trace = Schedule::new(geometry).unwrap();
    let two = Selection::TwoRecursions;
    let _ = committed_open_schedule(&trace, &static_schedule, true, &two).unwrap();
    #[cfg(feature = "test-utils")]
    {
        let join = Selection::force_join(geometry, static_geometry, Default::default())
            .unwrap()
            .unwrap();
        let selection = Selection::Join(join.clone());
        let _ = committed_open_schedule(&trace, &static_schedule, true, &selection).unwrap();
        for count in [0, 2, 64, usize::MAX] {
            let mut bad = join.clone();
            bad.trace_count = count;
            assert_eq!(
                committed_open_schedule(&trace, &static_schedule, true, &Selection::Join(bad)),
                Err(WhirError::JoinFormatMismatch)
            );
        }
    }
}

// keep: (e) S2 rejects a WHIR producer message that disagrees with the scheduled width
#[test]
fn executor_reports_the_bad_whir_message_index() {
    let schedule = Schedule::new(BitsGeometry { log_rows: 7 }).unwrap();
    let len = 1 << schedule.res();
    let table = opening_table(&schedule).unwrap();
    let context = OracleContext::Geometry(schedule);
    let oracle = Current::Host(Oracle {
        values: OracleValues::Owned(Vec::new()),
        tree: OracleTree::Owned(MerkleTree::empty(1).unwrap()),
    });
    let mut body = Body::new(context, HashSuite::Sha3_256, oracle, table);
    body.numeric = Some(
        HostNumeric::new(FoldedBridge {
            message: vec![F128::zero(); len],
            weight: vec![F128::zero(); len],
        })
        .unwrap(),
    );

    let mut program = Program::default();
    program.final_values(len - 1).unwrap();
    let schedule = program.schedule().unwrap();
    let mut observer = |_| {};
    let mut sink = Sink::empty(HostEngine::host(), &mut observer, None);
    sink.tasks = &program.tasks;
    sink.body = Some(body);
    let mut transcript = recorded_fixture(b"whir-wrong-width");
    assert_eq!(
        run_host_transcript(
            &schedule,
            &mut transcript,
            &mut Values::new(vec![None; len - 1], vec![]),
            &mut sink
        ),
        Err(Error {
            op_index: 0,
            kind: Failure::RoundWidth
        })
    );
}

struct WrongRoot<S>(S);

impl<S: OpSink> OpSink for WrongRoot<S> {
    fn round_message(
        &mut self,
        round: u32,
        inputs: ProducerInputs<'_>,
    ) -> Result<RoundMessage, Failure> {
        self.0.round_message(round, inputs)
    }

    fn computed_field(&mut self, slot: u32, inputs: ProducerInputs<'_>) -> Result<F128, Failure> {
        self.0.computed_field(slot, inputs)
    }

    fn computed_digest(
        &mut self,
        slot: u32,
        inputs: ProducerInputs<'_>,
    ) -> Result<[u8; 32], Failure> {
        let mut root = self.0.computed_digest(slot, inputs)?;
        root[0] ^= 1;
        Ok(root)
    }

    fn compute(&mut self, task: u32, inputs: ProducerInputs<'_>) -> Result<(), Failure> {
        self.0.compute(task, inputs)
    }
}

// keep: (e) S2 replay rejects a producer's wrong Merkle root against the assembled proof
#[test]
fn executor_reports_the_wrong_whir_root_index() {
    let geometry = BitsGeometry { log_rows: 7 };
    let shape = Schedule::from_levels_with_parameters(
        geometry,
        &[(3, 5, 6, Queries::All, None), (3, 2, 4, Queries::All, None)],
        OpeningParameters {
            bridge_grind_bits: None,
            closing_grind_bits: vec![None; 2],
        },
    )
    .unwrap();
    let mut fixture = recorded_fixture(b"whir-root-replay");
    let rows = Arc::from(vec![[0; 4]; 1 << geometry.log_rows]);
    let (_, state) =
        crate::commit::commit_with_schedule(geometry, shape, &rows, &mut fixture).unwrap();
    let ProverState {
        core,
        codeword,
        tree,
    } = state;
    let oracle = Current::Host(Oracle::level_zero(&core, codeword, tree).unwrap());
    let request = BitsOpening {
        geometry,
        row_point: &[F128::zero(); 7],
        column_point: &[F128::zero(); 8],
        columns: &[F128::zero(); 256],
    };
    let source = trace_source(core.context.clone(), core, oracle, &request).unwrap();
    let program = Program::trace(source.context.schedule()).unwrap();
    let schedule = program.schedule().unwrap();
    let mut replay_transcript = fixture.fork();
    let mut observer = |_| {};
    let mut sink = Sink::new(HostEngine::host(), &mut observer, source);
    sink.tasks = &program.tasks;
    let mut producer = WrongRoot(sink);
    let (slots, digests, _) = schedule.slot_counts();
    let mut produced =
        Values::with_digest_slots(vec![None; slots as usize], vec![None; digests as usize]);
    let result = run_host(
        &schedule,
        fixture.integer_prover_transcript(),
        &mut produced,
        &mut producer,
    )
    .unwrap();
    let proof = producer.0.single().unwrap();
    let root = match proof.levels[0].message {
        WhirLevelMessage::Intermediate { root, .. } => Some(root),
        WhirLevelMessage::Final { .. } => None,
    }
    .unwrap();
    let expected = schedule
        .ops()
        .iter()
        .position(|op| matches!(op, Op::AbsorbDigest { .. }))
        .unwrap();
    let check = replay(
        &schedule,
        replay_transcript.integer_prover_transcript(),
        &mut Values::new(vec![None; slots as usize], vec![root]),
        &result,
        &[],
        |slot, _| produced.read_field(slot),
    );
    assert!(
        matches!(check, Err(Mismatch(Error { op_index, kind: Failure::Digest })) if op_index == expected)
    );
}

// keep: (d) each scalar window numbers its own nonces and replays all draws from one receipt.
#[test]
fn scalar_and_closing_windows_replay_mixed_grinds() {
    use binary_jolt_verifier::grinding::GrindBits;
    struct Fields;
    impl OpSink for Fields {
        fn round_message(
            &mut self,
            _: u32,
            _: ProducerInputs<'_>,
        ) -> Result<RoundMessage, Failure> {
            Err(Failure::Sink)
        }
        fn computed_field(&mut self, slot: u32, _: ProducerInputs<'_>) -> Result<F128, Failure> {
            Ok(F128::from_raw(u128::from(slot) + 1))
        }
    }
    let bits = GrindBits::new(2);
    let shape = Schedule::from_levels_with_parameters(
        BitsGeometry { log_rows: 7 },
        &[(3, 5, 6, Queries::All, bits)],
        OpeningParameters {
            bridge_grind_bits: bits,
            closing_grind_bits: vec![None, bits, None, None, bits],
        },
    )
    .unwrap()
    .with_level_grinding(0, vec![bits, None, bits], None)
    .unwrap();
    let program = Program::trace(&shape).unwrap();
    let table = opening_table(&shape).unwrap();
    let oracle = Current::Host(Oracle {
        values: OracleValues::Owned(Vec::new()),
        tree: OracleTree::Owned(MerkleTree::empty(1).unwrap()),
    });
    let mut body = Body::new(
        OracleContext::Geometry(shape),
        HashSuite::Sha3_256,
        oracle,
        table,
    );
    let mut producer = recorded_fixture(b"scalar-receipts");
    let mut host = producer.fork();
    assert_eq!(program.windows.len(), 2);
    for (window, rounds) in program.windows.iter().zip([3, 5]) {
        let schedule = program.fold_schedule(window).unwrap();
        assert_eq!(schedule.slot_counts(), (3 * rounds, 0, 2));
        let values = || Values::new(vec![None; (3 * rounds) as usize], vec![]);
        let mut output = values();
        let run = run_host(
            &schedule,
            producer.integer_prover_transcript(),
            &mut output,
            &mut Fields,
        )
        .unwrap();
        assert_eq!(run.records.squeezed.len(), rounds as usize);
        assert_eq!(run.records.nonces.len(), 2);
        let reduced = replay(
            &schedule,
            host.integer_prover_transcript(),
            &mut values(),
            &run,
            &[],
            |slot, _| output.read_field(slot),
        )
        .unwrap();
        assert!(reduced.is_none());
        assert_eq!(
            EndState::capture(host.integer_prover_transcript()).unwrap(),
            run.end_state
        );
        let mut broken = run.records.clone();
        broken.nonces[1] = None;
        assert!(body.record_batch(window.kind, broken).is_err());
        body.record_batch(window.kind, run.records).unwrap();
    }
}
