use super::{
    batch_error, batch_rejection, column_error, copy, inspect, inspect_checked, preamble,
    prove_with_transcript, rejection, replay_bytes, support, terminal_batch, terminal_rounds,
    verify, wire, Arc, BinaryJoltBackend, BinaryJoltTranscript, BinaryJoltVerifierError,
    BitsCommitmentProver, BitsCommitmentScheme, BitsGeometry, BitsOpening, ByteAdmission, Event,
    FieldTranscript, HashSuite, Item, MachineConfig, NativeTranscriptExt, ProgramMode,
    ProverPreprocessing, RecordedTranscript, RecordedTranscriptExt, ScriptedLaneInspection,
    SheetFold, Single, Stream, VerifyRequest, Zero, F128,
};
use binary_jolt_transcript::RegrindingTranscript;
use binary_jolt_verifier::{
    commitment::{CommittedInput, OpeningRequest, StaticOpening},
    proof::stream::ReadSection,
    whir::{
        error::{WhirError, WhirPart, WhirPhase},
        join::CommittedOpeningProof,
        join_schedule::Selection,
        merkle::MerkleScratch,
        test_utils::SelectedWhirBits,
        wire::WhirCommitment,
        WhirBits,
    },
};
use jolt_field::One;
use std::ops::Range;

/// A tampered transcript can pass a few-bit grind by chance, so a proof-of-work
/// rejection is pinned to its phase and level, not to the first round.
fn proof_of_work_error(error: BinaryJoltVerifierError, expected: WhirPhase) {
    match error {
        BinaryJoltVerifierError::Opening(error) => match error.downcast_ref::<WhirError>() {
            Some(WhirError::PhaseProofOfWork {
                phase, level: 0, ..
            }) if *phase == expected => {}
            other => panic!("expected {expected:?} proof-of-work rejection, found {other:?}"),
        },
        other => panic!("expected opening rejection, found {other}"),
    }
}

fn opening_error(error: BinaryJoltVerifierError, expected: WhirError) {
    match error {
        BinaryJoltVerifierError::Opening(error) => {
            assert_eq!(error.downcast_ref::<WhirError>(), Some(&expected));
        }
        other => panic!("expected opening rejection, found {other}"),
    }
}

fn first_trace_leaf(items: &[Item], selection: &Selection) -> Range<usize> {
    // A trace with no prefix opens its entrance after the static prefix.
    let index = match selection {
        Selection::Join(join) if join.trace_count == 1 => join.static_count - 1,
        Selection::Join(_) | Selection::TwoRecursions => 0,
    };
    items
        .iter()
        .filter(|i| i.label == "whir.leaves")
        .nth(index)
        .unwrap()
        .range
        .clone()
}

// keep: (e) a selected join authenticates its two entrance hints and its tail
#[test]
fn forced_join_tampering_and_format_mismatch_reject() {
    let (statement, source, witness) = support::counting_loop_at(10);
    let config = MachineConfig {
        program: ProgramMode::Committed,
        ..MachineConfig::default()
    };
    let preprocessing = ProverPreprocessing::<SelectedWhirBits<true>>::new(
        Arc::clone(source.shared_bytecode().bytecode()),
        source.image(),
        config,
        (),
        source.program().metadata().entry_pc,
    )
    .unwrap();
    let ((proof, _), items) = wire::capture(|| {
        prove_with_transcript::<SelectedWhirBits<true>, RecordedTranscript>(
            &preprocessing,
            &statement,
            &witness,
            &BinaryJoltBackend::optimized(),
        )
        .unwrap()
    });
    verify(VerifyRequest::bytes(
        preprocessing.verifier(),
        &statement,
        &copy(preprocessing.verifier(), &statement, &proof),
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();

    let mut changed = copy(preprocessing.verifier(), &statement, &proof);
    let geometry = BitsGeometry { log_rows: 10 };
    let static_geometry = preprocessing.program().metadata().geometry;
    let parameters = preprocessing.registered_parameters().unwrap();
    let selection =
        SelectedWhirBits::<true>::selection(geometry, static_geometry, parameters).unwrap();
    let Selection::Join(join) = &selection else {
        panic!("expected a joined opening")
    };
    let root = wire::ranges(&items, "root", "digest")
        .nth(join.trace_count + join.static_count - 2)
        .unwrap();
    changed[root.start] ^= 1;
    proof_of_work_error(
        rejection(preprocessing.verifier(), &statement, &changed),
        WhirPhase::Batch,
    );

    let mut changed = copy(preprocessing.verifier(), &statement, &proof);
    // The first tail round carries the sumcheck claim batched with lambda_join.
    let mut entrances = items
        .iter()
        .filter(|item| item.label == "whir.leaves" && item.range.start >= root.end);
    let entrance = entrances.next().unwrap();
    let static_entrance = entrances.next().unwrap();
    let round = wire::ranges(&items, "computed", "fields")
        .find(|r| r.start >= static_entrance.range.end)
        .unwrap();
    assert_eq!(round.len(), 32);
    changed[round].fill(0);
    proof_of_work_error(
        rejection(preprocessing.verifier(), &statement, &changed),
        WhirPhase::Fold,
    );

    let mut changed = copy(preprocessing.verifier(), &statement, &proof);
    changed[first_trace_leaf(&items, &selection).start] ^= 1;
    opening_error(
        rejection(preprocessing.verifier(), &statement, &changed),
        WhirError::MerkleAuthentication { level: 0 },
    );

    let mut changed = copy(preprocessing.verifier(), &statement, &proof);
    // Positions are implicit: exchanging two distinct leaves changes which position opens each.
    let width = join.trace.levels()[join.trace_count - 1].leaf_bytes;
    let (first, others) = changed[entrance.range.clone()].split_at_mut(width);
    let distinct = others
        .chunks_exact_mut(width)
        .find(|row| **row != *first)
        .unwrap();
    first.swap_with_slice(distinct);
    opening_error(
        rejection(preprocessing.verifier(), &statement, &changed),
        WhirError::MerkleAuthentication { level: 0 },
    );

    let fallback = ProverPreprocessing::<WhirBits>::new(
        Arc::clone(source.shared_bytecode().bytecode()),
        source.image(),
        config,
        (),
        source.program().metadata().entry_pc,
    )
    .unwrap();
    let (mut fallback_proof, _) = prove_with_transcript::<WhirBits, RecordedTranscript>(
        &fallback,
        &statement,
        &witness,
        &BinaryJoltBackend::optimized(),
    )
    .unwrap();
    verify(VerifyRequest::bytes(
        fallback.verifier(),
        &statement,
        &fallback_proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();

    let selected_reads = wire::check(&proof, preprocessing.verifier(), &statement);
    let fallback_reads = wire::check(&fallback_proof, fallback.verifier(), &statement);
    let selected_at = selected_reads
        .section_start(ReadSection::MainOpening)
        .unwrap();
    let fallback_at = fallback_reads
        .section_start(ReadSection::MainOpening)
        .unwrap();
    assert!(matches!(
        Selection::new(geometry, static_geometry, parameters).unwrap(),
        Selection::TwoRecursions
    ));
    fallback_proof.truncate(fallback_at);
    fallback_proof.extend_from_slice(&proof[selected_at..]);
    let _ = rejection(fallback.verifier(), &statement, &fallback_proof);
    let _ = rejection(fallback.verifier(), &statement, &proof);

    // The wire has no format marker. Check the exact cross-grammar error at the
    // PCS boundary, using a fresh join of the same two committed tables.
    let checked = inspect_checked(&proof, preprocessing.verifier(), &statement).unwrap();
    let (_, mut transcript, inputs, (image, bytecode), _) =
        terminal_batch(&preprocessing, &statement, &proof);
    let columns = wire::outputs(&proof, &items, "reduce.cycles");
    let challenges = inputs.batch.draw_challenges(&mut transcript).unwrap();
    let claims = inputs.batch.expand(&columns).unwrap();
    let (points, _) = inputs
        .batch
        .verify_hosted(
            &inputs.claims,
            &inputs.points,
            &challenges,
            &claims,
            &terminal_rounds(&proof, &items),
            &[],
            &mut transcript,
            &[],
        )
        .unwrap();
    inputs.batch.append_output_claims(&mut transcript, &claims);
    let row_point = &points.bits_reduction.columns[0];
    let _ = SheetFold::new(witness.layout(), &columns, row_point, &mut transcript).unwrap();
    let rho = transcript.challenge_vector(8).unwrap();
    let trace = BitsOpening {
        geometry,
        column_point: &rho,
        row_point,
        columns: &columns,
    };
    let statics = StaticOpening {
        geometry: static_geometry,
        bytecode: bytecode.face_claim().unwrap(),
        image: Some(image.face_claim()),
    };
    let (commitment, state) = SelectedWhirBits::<true>::commit(
        &(),
        HashSuite::Sha3_256,
        &parameters,
        geometry,
        checked.trace_opening(),
        witness.bits(),
        &mut preamble::<_, BinaryJoltTranscript>(&checked, parameters.id()).unwrap(),
    )
    .unwrap();
    let joined = SelectedWhirBits::<true>::open_committed_dispatched(
        &(),
        state,
        preprocessing.statics().state.as_ref().unwrap(),
        &trace,
        &statics,
        &mut transcript,
    )
    .unwrap();
    assert!(matches!(&joined, CommittedOpeningProof::Joined(_)));
    let fallback_state = WhirBits::verify_commit(
        &(),
        HashSuite::Sha3_256,
        geometry,
        checked.trace_opening(),
        &commitment,
        &mut preamble::<_, BinaryJoltTranscript>(&checked, parameters.id()).unwrap(),
    )
    .unwrap();
    assert_eq!(
        WhirBits::verify_committed(
            fallback_state,
            fallback.key().unwrap().static_state(),
            &trace,
            &statics,
            CommittedInput::Owned(&joined),
            &mut transcript
        ),
        Err(WhirError::JoinFormatMismatch)
    );
}

// keep: (d) the WHIR stream binds the same transcript, commitment and opening
#[test]
fn whir_counting_loop_and_front_end_commitment_opening_tampering() {
    let (statement, source, witness) = support::counting_loop();
    let preprocessing = ProverPreprocessing::<WhirBits>::new(
        Arc::clone(source.shared_bytecode().bytecode()),
        source.image(),
        MachineConfig {
            program: ProgramMode::Committed,
            ..MachineConfig::default()
        },
        (),
        source.program().metadata().entry_pc,
    )
    .unwrap();
    let ((proof, prover), items) = wire::capture(|| {
        prove_with_transcript::<WhirBits, RecordedTranscript>(
            &preprocessing,
            &statement,
            &witness,
            &BinaryJoltBackend::optimized(),
        )
        .unwrap()
    });
    let header = inspect(&proof, preprocessing.verifier(), &statement).unwrap();
    let checked = inspect_checked(&proof, preprocessing.verifier(), &statement).unwrap();
    let geometry = BitsGeometry {
        log_rows: checked.log_T(),
    };
    let mut stream = header.stream();
    let commitment = WhirBits::read_stream_commitment(
        &mut stream,
        geometry,
        checked.trace_opening(),
        header.parameter_set(),
    )
    .unwrap();
    let selection = Selection::new(
        geometry,
        preprocessing.program().metadata().geometry,
        commitment.parameters,
    )
    .unwrap();
    let verifier = replay_bytes::<RecordedTranscript, _>(VerifyRequest::bytes(
        preprocessing.verifier(),
        &statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
    assert_eq!(prover.events(), verifier.events());
    assert_eq!(prover.state(), verifier.state());
    assert_eq!(
        prover
            .events()
            .iter()
            .filter(
                |event| matches!(event,Event::Absorb(bytes) if bytes.as_slice()==commitment.root)
            )
            .count(),
        1
    );
    assert_eq!(prover.label_count(b"binary-jolt/whir-join/v3"), 0);
    assert_eq!(prover.label_count(b"whir_bridge"), 0);
    assert_eq!(prover.opening_claim_count(), 806);
    let mut altered = copy(preprocessing.verifier(), &statement, &proof);
    altered[header.body_offset()] ^= 1;
    assert!(verify(VerifyRequest::bytes(
        preprocessing.verifier(),
        &statement,
        &altered,
        ByteAdmission::Execution,
        Single::default()
    ))
    .is_err());
    let mut altered = copy(preprocessing.verifier(), &statement, &proof);
    let after = stream.position();
    drop(altered.splice(after..after, F128::one().to_raw().to_le_bytes()));
    assert!(verify(VerifyRequest::bytes(
        preprocessing.verifier(),
        &statement,
        &altered,
        ByteAdmission::Execution,
        Single::default()
    ))
    .is_err());
    let mut altered = copy(preprocessing.verifier(), &statement, &proof);
    altered[first_trace_leaf(&items, &selection).start] ^= 1;
    match verify(VerifyRequest::bytes(
        preprocessing.verifier(),
        &statement,
        &altered,
        ByteAdmission::Execution,
        Single::default(),
    )) {
        Err(BinaryJoltVerifierError::Opening(error)) => assert_eq!(
            error.downcast_ref::<WhirError>(),
            Some(&WhirError::MerkleAuthentication { level: 0 }),
        ),
        other => panic!("expected changed WHIR leaf rejection, found {other:?}"),
    }
}

// keep: (e) each column must close on the original authenticated trace and static tables
#[test]
fn optimized_whir_binds_every_terminal_column_and_authenticated_commitment() {
    let (statement, source, witness) = support::separating_fixture();
    let preprocessing = ProverPreprocessing::<WhirBits>::new(
        Arc::clone(source.shared_bytecode().bytecode()),
        source.image(),
        MachineConfig {
            program: ProgramMode::Committed,
            ..MachineConfig::default()
        },
        (),
        source.program().metadata().entry_pc,
    )
    .unwrap();
    let ((proof, prover), items) = wire::capture(|| {
        prove_with_transcript::<WhirBits, RecordedTranscript>(
            &preprocessing,
            &statement,
            &witness,
            &BinaryJoltBackend::optimized(),
        )
        .unwrap()
    });
    let header = inspect(&proof, preprocessing.verifier(), &statement).unwrap();
    let checked = inspect_checked(&proof, preprocessing.verifier(), &statement).unwrap();
    let geometry = BitsGeometry {
        log_rows: checked.log_T(),
    };
    let mut stream = header.stream();
    let commitment = WhirBits::read_stream_commitment(
        &mut stream,
        geometry,
        checked.trace_opening(),
        header.parameter_set(),
    )
    .unwrap();
    let selection = Selection::new(
        geometry,
        preprocessing.program().metadata().geometry,
        commitment.parameters,
    )
    .unwrap();
    let verifier = replay_bytes::<RecordedTranscript, _>(VerifyRequest::bytes(
        preprocessing.verifier(),
        &statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
    let _ = replay_bytes::<RegrindingTranscript, _>(VerifyRequest::bytes(
        preprocessing.verifier(),
        &statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
    assert_eq!(prover.events(), verifier.events());
    assert_eq!(prover.state(), verifier.state());
    assert_eq!(
        prover
            .events()
            .iter()
            .filter(
                |event| matches!(event,Event::Absorb(bytes) if bytes.as_slice()==commitment.root)
            )
            .count(),
        1
    );
    assert_eq!(prover.label_count(b"binary-jolt/whir-join/v3"), 0);
    assert_eq!(prover.label_count(b"whir_bridge"), 0);
    assert_eq!(prover.opening_claim_count(), 806);

    let terminal = wire::outputs(&proof, &items, "reduce.cycles");
    let column_cells = wire::ranges(&items, "reduce.cycles", "output").collect::<Vec<_>>();
    assert_eq!(column_cells.len(), 256);
    let zero_columns: Vec<_> = (0..256)
        .filter(|column| {
            witness
                .bits()
                .iter()
                .all(|row| row[column / 64] & (1_u64 << (column % 64)) == 0)
        })
        .collect();
    let expected_zero_columns: Vec<_> = [66, 67, 69]
        .into_iter()
        .chain(73..=75)
        .chain(78..=79)
        // RAM chunk [5] at 81..112, bytecode chunks [4, 3] at 112..134.
        .chain(82..=111)
        .chain([126])
        .chain(132..=255)
        .collect();
    assert_eq!(
        zero_columns, expected_zero_columns,
        "small Separating fixture's unused selectors, increment bits and spare columns",
    );
    for &column in &zero_columns {
        assert_eq!(terminal[column], F128::zero());
    }

    let start = wire::check(&proof, preprocessing.verifier(), &statement)
        .section_start(ReadSection::MainOpening)
        .unwrap();
    let (_, mut transcript, inputs, (image, bytecode), _) =
        terminal_batch(&preprocessing, &statement, &proof);
    let challenges = inputs.batch.draw_challenges(&mut transcript).unwrap();
    let claims = inputs.batch.expand(&terminal).unwrap();
    let (points, _) = inputs
        .batch
        .verify_hosted(
            &inputs.claims,
            &inputs.points,
            &challenges,
            &claims,
            &terminal_rounds(&proof, &items),
            &[],
            &mut transcript,
            &[],
        )
        .unwrap();
    inputs.batch.append_output_claims(&mut transcript, &claims);
    let _ = SheetFold::new(
        witness.layout(),
        &terminal,
        &points.bits_reduction.columns[0],
        &mut transcript,
    )
    .unwrap();
    let rho = transcript.challenge_vector(8).unwrap();
    let opening_event = prover.batch_event_ends()[7] + 1;
    assert_eq!(
        prover.events()[opening_event - 1],
        Event::Challenges(rho.clone())
    );
    assert_eq!(transcript.state(), prover.inner_at(opening_event).state());
    let opening = BitsOpening {
        geometry,
        column_point: &rho,
        row_point: &points.bits_reduction.columns[0],
        columns: &terminal,
    };
    let statics = || StaticOpening {
        geometry: preprocessing.verifier().program().metadata().geometry,
        bytecode: bytecode.face_claim().unwrap(),
        image: Some(image.face_claim()),
    };
    let opening_state = |commitment: &WhirCommitment| {
        WhirBits::verify_commit(
            &(),
            HashSuite::Sha3_256,
            geometry,
            checked.trace_opening(),
            commitment,
            &mut preamble::<WhirBits, BinaryJoltTranscript>(&checked, 1).unwrap(),
        )
    };
    let verify_opening = |commitment: &WhirCommitment, trace: BitsOpening<'_>| {
        let request = OpeningRequest {
            trace,
            statics: Some(statics()),
        };
        WhirBits::verify_trace_stream(
            &(),
            opening_state(commitment).unwrap(),
            Some(preprocessing.key().unwrap().static_state()),
            &request,
            &mut Stream::new(&proof[start..], start),
            (
                &mut prover.inner_at(opening_event),
                &mut MerkleScratch::default(),
            ),
        )
    };
    verify_opening(&commitment, BitsOpening { ..opening }).unwrap();
    for column in 0..256 {
        let mut altered = copy(preprocessing.verifier(), &statement, &proof);
        altered[column_cells[column].start] ^= 1;
        column_error(
            batch_rejection(preprocessing.verifier(), &statement, &altered),
            column,
            checked.layout().used_columns(),
        );
        // Keep every prior transcript event and both points honest to isolate column binding.
        let mutated = wire::outputs(&altered, &items, "reduce.cycles");
        let changed = BitsOpening {
            columns: &mutated,
            ..opening
        };
        opening_error(
            verify_opening(&commitment, changed).unwrap_err(),
            WhirError::ClosingIdentityMismatch,
        );
    }

    let mut altered = copy(preprocessing.verifier(), &statement, &proof);
    let after = stream.position();
    drop(altered.splice(after..after, F128::one().to_raw().to_le_bytes()));
    let _ = batch_rejection(preprocessing.verifier(), &statement, &altered);
    // Commit sample counts are fixed on the wire. Check the exact cardinality
    // error directly on the commitment alongside the inserted-cell rejection.
    let mut wrong_count = commitment.clone();
    wrong_count.samples.push(F128::one());
    assert_eq!(
        opening_state(&wrong_count).err(),
        Some(WhirError::Shape {
            part: WhirPart::CommitSamples,
            expected: 0,
            actual: 1
        })
    );
    let mut altered = copy(preprocessing.verifier(), &statement, &proof);
    altered[header.body_offset()] ^= 1;
    batch_error(
        batch_rejection(preprocessing.verifier(), &statement, &altered),
        "spartan.outer",
    );
    let mut changed_root = commitment.clone();
    changed_root.root[0] ^= 1;
    opening_error(
        verify_opening(&changed_root, opening).unwrap_err(),
        WhirError::MerkleAuthentication { level: 0 },
    );
    let mut altered = copy(preprocessing.verifier(), &statement, &proof);
    altered[first_trace_leaf(&items, &selection).start] ^= 1;
    match rejection(preprocessing.verifier(), &statement, &altered) {
        BinaryJoltVerifierError::Opening(error) => assert_eq!(
            error.downcast_ref::<WhirError>(),
            Some(&WhirError::MerkleAuthentication { level: 0 })
        ),
        other => panic!("expected changed WHIR leaf rejection, found {other}"),
    }
}
