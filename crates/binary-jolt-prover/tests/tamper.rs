//! Whole-protocol rejection of independently changed proof and statement cells.
#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "invalid fixtures fail the enclosing test"
)]
#[path = "support/halt_columns.rs"]
mod halt_columns;
#[expect(
    dead_code,
    reason = "shared machine helpers serve the complete protocol corpus"
)]
mod support;
#[path = "support/tamper.rs"]
mod tamper_support;
#[path = "tamper/whir.rs"]
mod whir;
#[path = "configured/wire.rs"]
mod wire;

use binary_jolt_arith::Codec;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    commitment::{
        transparent::{
            TransparentBits, TransparentError, TransparentOpening, TransparentStaticOpening,
        },
        BitsCommitmentProver,
    },
    prover::{prove_with_transcript, ProverPreprocessing},
};
use binary_jolt_transcript::{schedule::Item, ScriptedLaneInspection};
use binary_jolt_verifier::{
    admission::descriptor::envelope::REGISTERED_PREFIX_BYTES,
    claims::bytecode_read::BytecodeReadAddressChallenges,
    commitment::{BitsCommitmentScheme, BitsGeometry, BitsOpening},
    error::{BinaryJoltVerifierError, ProofDecodeError},
    grinding::{GrindingError, PhaseTable},
    hash_suite::HashSuite,
    points::eq_index,
    program::{MachineConfig, ProgramMode},
    proof::{inspect, inspect_checked, stream::Stream},
    public::{
        bytecode::{BytecodeReadPoints, BytecodeWeights},
        image_init::word_weights,
    },
    stages::{
        memory::{
            bytecode as memory_bytecode, bytecode::Output as MemoryBytecodeBatchOutput,
            image as memory_image, image::Output as MemoryImageBatchOutput, read as memory_read,
            value as memory_value,
        },
        reduce::cycles::verify::{self as reduce_cycles, Inputs as TerminalInputs},
    },
    statement::Statement,
    transcript::{preamble, BinaryJoltTranscript},
    verifier::{
        read_router, replay_bytes, verify, ByteAdmission, SheetFold, Single, VerifyRequest,
    },
};
use jolt_field::{CanonicalBytes, Field, One, Zero, F128};
use jolt_poly::CompressedPoly;
use jolt_protocol_traits::claims::SumcheckChallenges;
use jolt_sumcheck::CompressedSumcheckProof;
use jolt_transcript::{FieldTranscript, Transcript};
use std::{
    cell::{Cell, RefCell},
    sync::Arc,
};
use support::{Event, NativeTranscriptExt, Program, RecordedTranscript, RecordedTranscriptExt};
use tamper_support::{batch_error, batch_rejection, copy, fixture, rejection};

fn column_error(error: BinaryJoltVerifierError, column: usize, used_columns: usize) {
    if column < used_columns {
        batch_error(error, "reduce.cycles");
    } else {
        // Padding has zero batch coefficients and is bound by the commitment opening.
        assert!(matches!(error, BinaryJoltVerifierError::Opening(_)));
    }
}

// keep: (e) each of the 294 transmitted outputs and both static faces have a binding check
#[test]
fn every_trace_and_static_wire_value_is_bound() {
    let ((statement, preprocessing, proof), items) = wire::capture(fixture);
    let key = preprocessing.verifier();
    let checked = inspect_checked(&proof, key, &statement).unwrap();
    let used_columns = checked.layout().used_columns();
    let mut changed = 0;
    for (label, count) in [
        ("spartan.outer", 3),
        ("router.slots", 5),
        ("router.cycles", 18),
        ("memory.read", 7),
        ("memory.value", 4),
        ("memory.bytecode", 1),
        ("reduce.cycles", 256),
    ] {
        let cells = wire::ranges(&items, label, "output")
            .take(count)
            .collect::<Vec<_>>();
        assert_eq!(cells.len(), count, "{label}");
        for (index, range) in cells.into_iter().enumerate() {
            let mut altered = proof.clone();
            altered[range.start] ^= 1;
            let error = batch_rejection(key, &statement, &altered);
            if label == "reduce.cycles" {
                column_error(error, index, used_columns);
            } else {
                batch_error(error, label);
            }
            changed += 1;
        }
    }
    assert_eq!(changed, 294);
    let mut altered = proof.clone();
    altered[wire::ranges(&items, "memory.image", "input")
        .next()
        .unwrap()
        .start] ^= 1;
    batch_error(batch_rejection(key, &statement, &altered), "memory.image");
    let halt_weights =
        halt_columns::halt_column_weights(checked.layout().configuration(), statement.device.panic);
    for (label, skip) in [("memory.bytecode", 1), ("memory.image", 0)] {
        let columns = wire::ranges(&items, label, "output")
            .skip(skip)
            .collect::<Vec<_>>();
        assert_eq!(columns.len(), 256);
        for (y, &halt_weight) in halt_weights.iter().enumerate() {
            let mut altered = proof.clone();
            altered[columns[y].start] ^= 1;
            let batch = if label == "memory.bytecode" && halt_weight == F128::zero() {
                "reduce.cycles"
            } else {
                label
            };
            batch_error(batch_rejection(key, &statement, &altered), batch);
        }
        let last = &columns[255];
        let mut short = proof.clone();
        drop(short.drain(last.clone()));
        let _ = rejection(key, &statement, &short);
        // A cut before the last column stops at the vector read, independent
        // of the coefficients that would otherwise slide into that cell.
        assert!(matches!(
            rejection(key, &statement, &short[..last.start]),
            BinaryJoltVerifierError::Wire { at, error: ProofDecodeError::Truncated }
                if at == columns[0].start
        ));
        let mut extra = proof.clone();
        drop(extra.splice(last.end..last.end, [0; 16]));
        assert!(matches!(
            rejection(key, &statement, &extra),
            BinaryJoltVerifierError::Wire {
                at: 0,
                error: ProofDecodeError::Length
            }
        ));
    }
}

// keep: (e) altered and omitted rounds must fail for each native batch
#[test]
fn each_batch_binds_its_round_coefficients_and_round_count() {
    let ((statement, preprocessing, proof), items) = wire::capture(fixture);
    let key = preprocessing.verifier();
    let reads = wire::check(&proof, key, &statement);
    for label in [
        "spartan.outer",
        "router.slots",
        "router.cycles",
        "memory.read",
        "memory.image",
        "memory.value",
        "memory.bytecode",
        "reduce.cycles",
    ] {
        let mut rounds = wire::ranges(&items, label, "fields");
        let first = rounds.next().unwrap();
        let mut altered = proof.clone();
        altered[first.start] ^= 1;
        batch_error(batch_rejection(key, &statement, &altered), label);
        let last = rounds.last().unwrap_or(first);
        let end = reads
            .nonce_offsets()
            .find(|(at, _)| *at == last.end)
            .map_or(last.end, |(at, _)| at + 8);
        let mut altered = proof.clone();
        drop(altered.drain(last.start..end));
        let _ = rejection(key, &statement, &altered);
        // A short round is reported at its start, before checking the suffix.
        assert!(
            matches!(rejection(key,&statement,&proof[..last.end-1]),
            BinaryJoltVerifierError::Wire{at,error:ProofDecodeError::Truncated} if at==last.start),
            "{label}"
        );
    }
}

// keep: (e) the public route still binds all update and address outputs
#[test]
fn public_proofs_reject_changed_update_and_address_cells_at_their_batch() {
    let (statement, preprocessing, witness) =
        support::program_fixture_in(Program::Separating, 6, ProgramMode::Public);
    let ((proof, _), items) = wire::capture(|| {
        prove_with_transcript::<TransparentBits, BinaryJoltTranscript>(
            &preprocessing,
            &statement,
            &witness,
            &BinaryJoltBackend::optimized(),
        )
        .unwrap()
    });
    let _ = wire::check(&proof, preprocessing.verifier(), &statement);
    assert!(items.iter().all(|i| i.label != "memory.image"));
    for (label, count) in [("memory.value", 4), ("memory.bytecode", 1)] {
        let cells = wire::ranges(&items, label, "output").collect::<Vec<_>>();
        assert_eq!(cells.len(), count);
        for range in cells {
            let mut altered = proof.clone();
            altered[range.start] ^= 1;
            batch_error(
                batch_rejection(preprocessing.verifier(), &statement, &altered),
                label,
            );
        }
    }
}

// keep: (e) every public machine input changes the relation or its admission
#[test]
fn every_public_statement_field_is_bound() {
    let (statement, preprocessing, proof) = fixture();
    let altered = support::wrong_entry(&preprocessing);
    batch_error(
        batch_rejection(altered.verifier(), &statement, &proof),
        "spartan.outer",
    );
    let mut altered = statement.clone();
    altered.device.inputs[0] ^= 1;
    batch_error(
        batch_rejection(preprocessing.verifier(), &altered, &proof),
        "spartan.outer",
    );
    let mut altered = statement.clone();
    altered.device.outputs[0] ^= 1;
    batch_error(
        batch_rejection(preprocessing.verifier(), &altered, &proof),
        "spartan.outer",
    );
    let mut altered = statement.clone();
    altered.device.panic = true;
    batch_error(
        batch_rejection(preprocessing.verifier(), &altered, &proof),
        "spartan.outer",
    );
    let mut altered = copy(preprocessing.verifier(), &statement, &proof);
    assert_eq!(altered[REGISTERED_PREFIX_BYTES], 8);
    altered[REGISTERED_PREFIX_BYTES] = 7;
    assert!(matches!(
        rejection(preprocessing.verifier(), &statement, &altered),
        BinaryJoltVerifierError::Wire {
            at: 0,
            error: ProofDecodeError::Length
        }
    ));
    for field in 0..18 {
        let mut altered = statement.clone();
        let m = &mut altered.device.memory_layout;
        let cells = [
            &mut m.program_size,
            &mut m.max_trusted_advice_size,
            &mut m.trusted_advice_start,
            &mut m.trusted_advice_end,
            &mut m.max_untrusted_advice_size,
            &mut m.untrusted_advice_start,
            &mut m.untrusted_advice_end,
            &mut m.max_input_size,
            &mut m.max_output_size,
            &mut m.input_start,
            &mut m.input_end,
            &mut m.output_start,
            &mut m.output_end,
            &mut m.stack_size,
            &mut m.stack_end,
            &mut m.heap_size,
            &mut m.heap_end,
            &mut m.io_end,
        ];
        *cells[field] ^= 1;
        assert!(
            matches!(
                rejection(preprocessing.verifier(), &altered, &proof),
                BinaryJoltVerifierError::NonCanonicalMemoryLayout
                    | BinaryJoltVerifierError::MemoryLayout(_)
            ),
            "memory field {field}"
        );
    }
}

type TerminalBatch<S> = (
    <S as BitsCommitmentScheme>::VerifierState,
    BinaryJoltTranscript,
    TerminalInputs,
    (MemoryImageBatchOutput, MemoryBytecodeBatchOutput),
    BytecodeReadPoints<F128>,
);

fn terminal_batch<S: BitsCommitmentProver>(
    preprocessing: &ProverPreprocessing<S>,
    statement: &Statement,
    proof: &[u8],
) -> TerminalBatch<S> {
    let header = inspect(proof, preprocessing.verifier(), statement).unwrap();
    let checked = inspect_checked(proof, preprocessing.verifier(), statement).unwrap();
    let mut session = read_router::<_, BinaryJoltTranscript>(&checked, &header, None, &[]).unwrap();
    let cycles = session.read_cycles(&checked).unwrap().output;
    let slots = session.slots;
    let channel = &mut session.channel;
    let read =
        memory_read::verify::verify_stream(&checked, channel, &mut session.phases, &slots, &cycles)
            .unwrap()
            .output;
    let image = memory_image::verify::verify_stream(&checked, channel, &slots, &read).unwrap();
    let value = memory_value::verify::verify_stream(
        &checked,
        channel,
        &slots,
        &read,
        Some(&image),
        &Default::default(),
        Default::default(),
        |_, _| None,
    )
    .unwrap();
    let inputs =
        memory_bytecode::verify::from_upstream(&checked, &slots, &cycles, &read, &value, None)
            .unwrap();
    let bytecode_points = inputs.batch.bytecode_read_address.public_points().clone();
    let bytecode = inputs.verify_native_stream(&checked, channel).unwrap();
    let terminal =
        reduce_cycles::from_upstream(&checked, &slots, &cycles, &read, &value, &bytecode).unwrap();
    session.phases.finish().unwrap();
    let transcript = session.channel.transcript;
    (
        session.trace,
        transcript,
        terminal,
        (image, bytecode),
        bytecode_points,
    )
}

/// The clear reference sumcheck checks every transmitted terminal coefficient.
fn terminal_rounds(proof: &[u8], items: &[Item]) -> CompressedSumcheckProof<F128> {
    let round_polynomials = wire::ranges(items, "reduce.cycles", "fields")
        .map(|range| CompressedPoly::new(wire::values(proof, range)))
        .collect();
    let pow_nonces = wire::ranges(items, "reduce.cycles", "nonce")
        .map(|range| u64::from_le_bytes(proof[range].try_into().unwrap()))
        .collect();
    CompressedSumcheckProof {
        round_polynomials,
        pow_nonces,
    }
}

// keep: (e) a forged pair of padding columns can preserve an early fold
#[test]
fn columns_must_be_absorbed_before_drawing_the_opening_point() {
    let (statement, source, witness) = support::counting_loop_at(8);
    let preprocessing = ProverPreprocessing::<TransparentBits>::new(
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
    let ((mut proof, recorded), items) = wire::capture(|| {
        prove_with_transcript::<TransparentBits, RecordedTranscript>(
            &preprocessing,
            &statement,
            &witness,
            &BinaryJoltBackend::optimized(),
        )
        .unwrap()
    });
    let mut terminal = wire::outputs(&proof, &items, "reduce.cycles");
    let geometry = BitsGeometry { log_rows: 8 };
    let (state, mut transcript, inputs, _, _) = terminal_batch(&preprocessing, &statement, &proof);
    let challenges = inputs.batch.draw_challenges(&mut transcript).unwrap();
    let honest = inputs.batch.expand(&terminal).unwrap();
    let (points, _) = inputs
        .batch
        .verify_hosted(
            &inputs.claims,
            &inputs.points,
            &challenges,
            &honest,
            &terminal_rounds(&proof, &items),
            &[],
            &mut transcript,
            &[],
        )
        .unwrap();
    let cycle = &points.bits_reduction.columns[0];
    let first_column_event = recorded.batch_event_ends()[7] - 256;
    assert_eq!(
        transcript.state(),
        recorded.inner_at(first_column_event).state()
    );
    inputs.batch.append_output_claims(&mut transcript, &honest);
    let mut early_transcript = recorded.inner_at(first_column_event);
    let _ = SheetFold::new(witness.layout(), &terminal, cycle, &mut early_transcript).unwrap();
    let early_rho = early_transcript.challenge_vector(8).unwrap();
    let columns = [254, 255];
    for column in columns {
        assert_eq!(
            inputs
                .batch
                .bits_reduction
                .column_weight(column, cycle, &challenges.bits_reduction)
                .unwrap(),
            F128::zero()
        );
        assert!(column >= witness.layout().used_columns());
    }
    let differences = [
        eq_index(&early_rho, 255).unwrap(),
        eq_index(&early_rho, 254).unwrap(),
    ];
    assert!(differences
        .iter()
        .all(|difference| *difference != F128::zero()));
    let original = terminal.clone();
    for (column, difference) in columns.into_iter().zip(differences) {
        terminal[column] += difference;
    }
    for (range, value) in wire::ranges(&items, "reduce.cycles", "output").zip(&terminal) {
        proof[range].copy_from_slice(&value.to_raw().to_le_bytes());
    }
    let malicious = inputs.batch.expand(&terminal).unwrap();
    assert_eq!(honest.bytecode_read_cycle, malicious.bytecode_read_cycle);
    assert_eq!(honest.ram_ra_product, malicious.ram_ra_product);
    let early = BitsOpening {
        geometry,
        column_point: &early_rho,
        row_point: cycle,
        columns: &terminal,
    };
    let early_honest = BitsOpening {
        columns: &original,
        ..early
    };
    assert_eq!(early.value(), early_honest.value());
    inputs
        .batch
        .append_output_claims(&mut early_transcript, &malicious);
    let rows = items
        .iter()
        .find(|item| item.label == "trace.rows")
        .unwrap()
        .range
        .start;
    assert!(matches!(
        TransparentBits::verify_opening(
            &(),
            state,
            &early,
            &TransparentOpening::read_stream(&mut Stream::new(&proof[rows..], rows), geometry)
                .unwrap(),
            &mut early_transcript
        ),
        Err(TransparentError::Evaluation)
    ));
    let mut proper = recorded.inner_at(first_column_event);
    inputs.batch.append_output_claims(&mut proper, &malicious);
    let _ = SheetFold::new(witness.layout(), &terminal, cycle, &mut proper).unwrap();
    let rho = proper.challenge_vector(8).unwrap();
    assert_ne!(rho, early_rho);
    let proper_claim = BitsOpening {
        column_point: &rho,
        ..early
    };
    let proper_honest = BitsOpening {
        column_point: &rho,
        columns: &original,
        ..early
    };
    assert_ne!(proper_claim.value(), proper_honest.value());
    match replay_bytes::<BinaryJoltTranscript, _>(VerifyRequest::bytes(
        preprocessing.verifier(),
        &statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    )) {
        Err(BinaryJoltVerifierError::Opening(error)) => assert!(matches!(
            error.downcast_ref::<TransparentError>(),
            Some(TransparentError::Evaluation)
        )),
        Err(error) => panic!("unexpected rejection: {error}"),
        Ok(_) => panic!("premature opening point was accepted"),
    }
}

// keep: (e) bounds and short words must fail at the first protected draw
#[test]
fn front_end_nonce_predicate_and_canonical_wire_are_checked_at_t11() {
    let (statement, verifier, witness) = support::counting_loop_at(11);
    let preprocessing = verifier;
    let (proof, _) = prove_with_transcript::<TransparentBits, BinaryJoltTranscript>(
        &preprocessing,
        &statement,
        &witness,
        &BinaryJoltBackend::optimized(),
    )
    .unwrap();
    verify(VerifyRequest::bytes(
        preprocessing.verifier(),
        &statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
    let checked = inspect_checked(&proof, preprocessing.verifier(), &statement).unwrap();
    let b = u8::try_from(checked.log_K_bytecode()).unwrap();
    let plan = PhaseTable::new(
        11,
        usize::from(b),
        checked.log_K_ram(),
        checked.program_shape().log_image_words(),
    )
    .unwrap();
    let bits = plan.nonce_bits().next().unwrap();
    assert_eq!(bits.get(), 5);
    let header = inspect(&proof, preprocessing.verifier(), &statement).unwrap();
    let mut stream = header.stream();
    let commitment = TransparentBits::read_stream_commitment(
        &mut stream,
        BitsGeometry { log_rows: 11 },
        checked.trace_opening(),
        header.parameter_set(),
    )
    .unwrap();
    let nonce_start = stream.position();
    let reads = wire::check(&proof, preprocessing.verifier(), &statement);
    assert_eq!(reads.nonce_offsets().next(), Some((nonce_start, bits)));
    let mut transcript = preamble::<TransparentBits, BinaryJoltTranscript>(&checked, 1).unwrap();
    let _state = TransparentBits::verify_commit(
        &(),
        HashSuite::Sha3_256,
        BitsGeometry { log_rows: 11 },
        checked.trace_opening(),
        &commitment,
        &mut transcript,
    )
    .unwrap();
    let prepared = binary_jolt_transcript::prepare_public_grind(&transcript).unwrap();
    let failing = (0..bits.nonce_bound())
        .map(|nonce| u32::try_from(nonce).unwrap())
        .find(|nonce| {
            prepared.check_word(u64::from(*nonce)).trailing_zeros() < u32::from(bits.get())
        })
        .unwrap();
    let mut altered = copy(preprocessing.verifier(), &statement, &proof);
    altered[nonce_start..nonce_start + 8].copy_from_slice(&u64::from(failing).to_le_bytes());
    let error = rejection(preprocessing.verifier(), &statement, &altered);
    assert!(matches!(error,
        BinaryJoltVerifierError::Batch { batch: "spartan.outer", source }
        if matches!(*source, BinaryJoltVerifierError::Grinding(GrindingError::PredicateFailed { site: 0 }))
    ));
    for word in [bits.nonce_bound(), 1_u64 << 32, 1_u64 << 63] {
        altered[nonce_start..nonce_start + 8].copy_from_slice(&word.to_le_bytes());
        assert!(
            matches!(rejection(preprocessing.verifier(),&statement,&altered),
            BinaryJoltVerifierError::Wire{at,error:ProofDecodeError::ProofShape} if at==nonce_start)
        );
    }
    let bound = bits.nonce_bound() - 1;
    let encoded = bound.to_le_bytes();
    assert_eq!(
        Stream::new(&encoded, nonce_start)
            .nonce(Some(bits))
            .unwrap(),
        Some(u32::try_from(bound).unwrap())
    );
    for tail in 0..8 {
        assert!(
            matches!(rejection(preprocessing.verifier(),&statement,&proof[..nonce_start+tail]),
            BinaryJoltVerifierError::Wire{at,error:ProofDecodeError::Truncated} if at==nonce_start)
        );
    }
    let mut missing = proof.clone();
    drop(missing.drain(nonce_start..nonce_start + 8));
    let _ = rejection(preprocessing.verifier(), &statement, &missing);
    let mut extra = proof;
    drop(extra.splice(nonce_start..nonce_start, [0; 8]));
    let _ = rejection(preprocessing.verifier(), &statement, &extra);
}

// Reprove the suffix against the forged wire values, so a later rejection cannot
// be explained by stale sumcheck challenges or grinding nonces.
thread_local! {
    static SUBSTITUTED_COLUMNS: RefCell<Option<(usize, Vec<F128>)>> = const { RefCell::new(None) };
}
thread_local! {
    static ABSORB_INDEX: Cell<usize> = const { Cell::new(0) };
}
fn substitute_columns(bytes: &mut [u8]) {
    let index = ABSORB_INDEX.with(|value| {
        let index = value.get();
        value.set(index + 1);
        index
    });
    SUBSTITUTED_COLUMNS.with(|cell| {
        if let Some((first, columns)) = cell.borrow().as_ref() {
            if let Some(column) = index
                .checked_sub(*first)
                .and_then(|offset| columns.get(offset))
            {
                assert_eq!(bytes.len(), 16);
                column.to_bytes_le(bytes);
            }
        }
    });
}

fn null_vector(mut equations: Vec<Vec<F128>>, variables: usize) -> Vec<F128> {
    let mut pivots = Vec::new();
    for column in 0..variables {
        let row = pivots.len();
        let Some(pivot) = (row..equations.len()).find(|r| equations[*r][column] != F128::zero())
        else {
            continue;
        };
        equations.swap(row, pivot);
        let inverse = equations[row][column].inverse().unwrap();
        for value in &mut equations[row] {
            *value *= inverse;
        }
        let normalized = equations[row].clone();
        for (other, equation) in equations.iter_mut().enumerate() {
            if other != row {
                let scale = equation[column];
                for (value, pivot_value) in equation.iter_mut().zip(&normalized) {
                    *value -= scale * *pivot_value;
                }
            }
        }
        pivots.push(column);
    }
    let free = (0..variables)
        .find(|column| !pivots.contains(column))
        .unwrap();
    let mut vector = vec![F128::zero(); variables];
    vector[free] = F128::one();
    for (row, pivot) in pivots.into_iter().enumerate() {
        vector[pivot] = -equations[row][free];
    }
    for equation in equations {
        assert_eq!(
            equation
                .iter()
                .zip(&vector)
                .map(|(a, b)| *a * *b)
                .sum::<F128>(),
            F128::zero()
        );
    }
    vector
}

// keep: (e) static-column substitutions must fail after the prover recomputes the suffix
#[test]
fn static_columns_must_precede_their_role_challenges() {
    use binary_jolt_verifier::commitment::{Face, FaceClaim, StaticOpening};
    use binary_jolt_verifier::transcript::with_recorded_absorb_override;
    let (statement, preprocessing, witness) = support::counting_loop_at(8);
    let (proof, recorded) = prove_with_transcript::<TransparentBits, RecordedTranscript>(
        &preprocessing,
        &statement,
        &witness,
        &BinaryJoltBackend::optimized(),
    )
    .unwrap();
    let (_, _, _, (image, bytecode), public_points) =
        terminal_batch(&preprocessing, &statement, &proof);
    let metadata = preprocessing.verifier().program().metadata();
    for (face, batch_index) in [(Face::Image, 4), (Face::Bytecode, 6)] {
        let event = recorded.batch_event_ends()[batch_index] - 256;
        let mut early = recorded.inner_at(event);
        let rho = early.challenge_vector(8).unwrap();
        let original = match face {
            Face::Image => image.face_claim(),
            Face::Bytecode => bytecode.face_claim().unwrap(),
        };
        let (pairs, forms) = match face {
            Face::Image => {
                // Native PoW checks are byte squeezes; field events here are round coordinates.
                let m = metadata.geometry.log_image_words();
                let mut u: Vec<_> = recorded.events()[..event]
                    .iter()
                    .rev()
                    .filter_map(|event| {
                        if let Event::Challenges(value) = event {
                            value.first().copied()
                        } else {
                            None
                        }
                    })
                    .take(m)
                    .collect();
                u.reverse();
                (
                    vec![0, 1],
                    vec![word_weights(&u[..2], &public_points.r_bit).unwrap()],
                )
            }
            Face::Bytecode => {
                let mut before = recorded.inner_at(recorded.batch_event_ends()[5]);
                let coefficients = BytecodeReadAddressChallenges::from_transcript_values(
                    (0..17).map(|_| before.challenge().unwrap()),
                )
                .unwrap();
                let weights = BytecodeWeights::new(&public_points, &coefficients).unwrap();
                let codec = Codec::new(metadata.lowest_address, metadata.pc_base);
                let baseline = weights
                    .from_columns(&[F128::zero(); 256], &codec, original.row_point)
                    .unwrap();
                let mut forms = vec![[F128::zero(); 256]; 6];
                forms[0] = halt_columns::halt_column_weights(
                    codec.configuration(),
                    statement.device.panic,
                );
                for y in 0..256 {
                    let mut basis = [F128::zero(); 256];
                    basis[y] = F128::one();
                    let folds = weights
                        .from_columns(&basis, &codec, original.row_point)
                        .unwrap();
                    for h in 0..5 {
                        forms[h + 1][y] = folds[h] - baseline[h];
                    }
                }
                (vec![0, 23, 58, 89, 119, 120, 127], forms)
            }
        };
        let equations = forms
            .iter()
            .map(|form| {
                pairs
                    .iter()
                    .map(|y| rho[7] * form[*y] + (F128::one() + rho[7]) * form[*y + 128])
                    .collect()
            })
            .collect();
        let solution = null_vector(equations, pairs.len());
        let mut columns = original.columns.to_vec();
        for (y, scale) in pairs.into_iter().zip(solution) {
            columns[y] += scale * rho[7];
            columns[y + 128] += scale * (F128::one() + rho[7]);
        }
        assert_ne!(columns, original.columns);
        for form in forms {
            let fold =
                |values: &[F128]| form.iter().zip(values).map(|(a, b)| *a * *b).sum::<F128>();
            assert_eq!(fold(&columns), fold(original.columns));
        }
        for value in &columns {
            early.append(value);
        }
        let forged = FaceClaim {
            row_point: original.row_point,
            column_point: &rho,
            columns: &columns,
        };
        for y in 0..128 {
            let fold =
                |values: &[F128]| (F128::one() + rho[7]) * values[y] + rho[7] * values[y + 128];
            assert_eq!(fold(&columns), fold(original.columns));
        }
        let opening = match face {
            Face::Image => StaticOpening {
                geometry: metadata.geometry,
                bytecode: bytecode.face_claim().unwrap(),
                image: Some(forged),
            },
            Face::Bytecode => StaticOpening {
                geometry: metadata.geometry,
                bytecode: forged,
                image: Some(image.face_claim()),
            },
        };
        TransparentBits::verify_static_opening(
            &(),
            preprocessing.key().unwrap().static_state(),
            &opening,
            &TransparentStaticOpening,
            &mut early,
        )
        .unwrap();
        let absorb_index = recorded.events()[..event]
            .iter()
            .enumerate()
            .filter(|(index, event)| {
                matches!(event, Event::Absorb(_))
                    && !matches!(recorded.events().get(index + 1), Some(Event::Squeeze(8)))
            })
            .count();
        SUBSTITUTED_COLUMNS.with(|cell| *cell.borrow_mut() = Some((absorb_index, columns.clone())));
        ABSORB_INDEX.with(|value| value.set(0));
        let ((mut changed, _), items) = wire::capture(|| {
            with_recorded_absorb_override(
                |bytes| substitute_columns(bytes.as_mut_slice()),
                || {
                    prove_with_transcript::<TransparentBits, RecordedTranscript>(
                        &preprocessing,
                        &statement,
                        &witness,
                        &BinaryJoltBackend::optimized(),
                    )
                    .unwrap()
                },
            )
        });
        SUBSTITUTED_COLUMNS.set(None);
        let (label, skip) = match face {
            Face::Image => ("memory.image", 0),
            Face::Bytecode => ("memory.bytecode", 1),
        };
        let ranges = wire::ranges(&items, label, "output")
            .skip(skip)
            .collect::<Vec<_>>();
        assert_eq!(ranges.len(), columns.len());
        for (range, value) in ranges.into_iter().zip(columns) {
            changed[range].copy_from_slice(&value.to_raw().to_le_bytes());
        }
        assert!(matches!(
            verify(VerifyRequest::bytes(
                preprocessing.verifier(),
                &statement,
                &changed,
                ByteAdmission::Execution,
                Single::default()
            )),
            Err(BinaryJoltVerifierError::Opening(_))
        ));
    }
}

#[path = "support/difftest.rs"]
mod difftest;
