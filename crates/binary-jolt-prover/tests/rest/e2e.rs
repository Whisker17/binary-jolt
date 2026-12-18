//! Complete binary-field RV64I protocol execution on interpreted programs.
#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "fixture failures fail their enclosing test"
)]
#![expect(
    non_snake_case,
    reason = "protocol dimensions follow mathematical notation"
)]
#[expect(
    dead_code,
    reason = "shared machine helpers serve the complete protocol corpus"
)]
#[path = "../support/mod.rs"]
mod support;
use binary_jolt_arith::{Configuration, Variant};
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::commitment::{transparent::TransparentBits, BitsCommitmentProver};
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::plane::BinaryJoltWitness;
use binary_jolt_prover::prover::{prove, prove_with_transcript, wire_log, ProverPreprocessing};
use binary_jolt_transcript::{schedule::Item, RegrindingTranscript, ScriptedLaneInspection};
use binary_jolt_verifier::commitment::BitsGeometry;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::program::{MachineConfig, ProgramMode};
use binary_jolt_verifier::proof::{
    inspect,
    stream::{ProofReads, ReadSection},
};
use binary_jolt_verifier::statement::Statement;
use binary_jolt_verifier::verifier::{
    replay_bytes, verify, ByteAdmission, Bytes, Single, VerifyRequest,
};
use binary_jolt_verifier::whir::test_utils::SelectedWhirBits;
use binary_jolt_verifier::whir::{join_schedule::Selection, WhirBits};
use std::collections::HashSet;
use std::sync::Arc;
use support::{
    Event, NativeTranscriptExt, Program, RecordedTranscript, RecordedTranscriptExt, PROGRAMS,
};

const MODES: [ProgramMode; 2] = [ProgramMode::Public, ProgramMode::Committed];

trait Scheme: BitsCommitmentProver<ProverSetup = (), VerifierSetup = ()> {}
impl<S: BitsCommitmentProver<ProverSetup = (), VerifierSetup = ()>> Scheme for S {}

fn request<'a, S: Scheme>(
    preprocessing: &'a ProverPreprocessing<S>,
    statement: &'a Statement,
    proof: &'a [u8],
) -> VerifyRequest<S, Bytes<'a, S>, Single> {
    VerifyRequest::bytes(
        preprocessing.verifier(),
        statement,
        proof,
        ByteAdmission::Execution,
        Single::default(),
    )
}

/// One program proved under `S` and replayed by its verifier.
struct Run<S: Scheme> {
    statement: Statement,
    witness: BinaryJoltWitness,
    preprocessing: ProverPreprocessing<S>,
    proof: Vec<u8>,
    prover: RecordedTranscript,
    wire: Vec<Item>,
}

fn roundtrip<S: Scheme>(program: Program, log_T: u8, mode: ProgramMode) -> Run<S> {
    let (statement, source, witness) = support::program_fixture(program, log_T);
    let config = MachineConfig {
        program: mode,
        ..MachineConfig::default()
    };
    let preprocessing = ProverPreprocessing::<S>::new(
        Arc::clone(source.shared_bytecode().bytecode()),
        source.image(),
        config,
        (),
        source.program().metadata().entry_pc,
    )
    .unwrap();
    assert_eq!(preprocessing.verifier().config(), config);
    let backend = BinaryJoltBackend::optimized();
    let (result, mut logs) = wire_log::capture(|| {
        prove_with_transcript::<S, RecordedTranscript>(
            &preprocessing,
            &statement,
            &witness,
            &backend,
        )
    });
    let (proof, prover) = result.unwrap();
    let verifier =
        replay_bytes::<RecordedTranscript, _>(request(&preprocessing, &statement, &proof)).unwrap();
    let committed = mode == ProgramMode::Committed;
    let batch_states = prover.batch_states();
    assert_eq!(batch_states.len(), if committed { 8 } else { 7 });
    assert_eq!(batch_states, verifier.batch_states());
    assert_eq!(prover.events(), verifier.events());
    let mut static_label = [0; 32];
    static_label[..16].copy_from_slice(b"whir_static_open");
    let after_trace = verifier
        .events()
        .iter()
        .position(|event| matches!(event, Event::Absorb(bytes) if bytes.as_slice() == static_label))
        .unwrap_or(verifier.events().len());
    assert_eq!(
        prover.inner_at(after_trace).state(),
        verifier.inner_at(after_trace).state()
    );
    assert_eq!(prover.state(), verifier.state());
    Run {
        statement,
        witness,
        preprocessing,
        proof,
        prover,
        wire: logs.pop().unwrap(),
    }
}

fn run_program<S: Scheme>(program: Program, log_T: u8, mode: ProgramMode) -> HashSet<Variant> {
    let Run {
        statement,
        witness,
        preprocessing,
        proof,
        wire,
        ..
    } = roundtrip::<S>(program, log_T, mode);
    let rows = witness.bytecode().rows();
    let valid_rows = rows.iter().filter(|row| row.variant.is_some()).count();
    assert_eq!(
        witness.layout().log_K_bytecode(),
        valid_rows.next_power_of_two().trailing_zeros() as usize,
        "{} uses the smallest bytecode cube",
        program.name()
    );
    let last_ram_word = witness.initial_ram().last().unwrap().0 as usize;
    assert_eq!(
        witness.layout().log_K_ram(),
        5_usize.max((last_ram_word + 1).next_power_of_two().trailing_zeros() as usize),
        "{} uses the smallest RAM cube",
        program.name()
    );
    let reads =
        ProofReads::capture(|| verify(request(&preprocessing, &statement, &proof))).unwrap();
    let committed = mode == ProgramMode::Committed;
    assert_eq!(
        wire.iter().any(|item| item.label == "memory.image"),
        committed
    );
    assert_eq!(
        wire.iter()
            .filter(|item| item.label == "memory.bytecode" && item.kind == "output")
            .count(),
        if committed { 257 } else { 1 }
    );
    let opening = reads.section_start(ReadSection::MainOpening).unwrap();
    assert!(opening < proof.len());
    assert_eq!(
        proof.len() - opening,
        wire.iter()
            .filter(|item| item.range.start >= opening)
            .map(|item| item.range.len())
            .sum::<usize>()
    );
    reads
        .replay(&proof, || {
            Ok(inspect(&proof, preprocessing.verifier(), &statement)?.body_offset())
        })
        .unwrap();
    Configuration::default()
        .variants()
        .enumerate()
        .filter(|&(selector, _)| witness.variant_cycles()[selector] != 0)
        .map(|(_, variant)| variant)
        .collect()
}

#[test]
fn five_programs_all_sizes_and_variants() {
    let mut variants = HashSet::new();
    for program in PROGRAMS {
        for log_T in [6, 8, 10] {
            for mode in MODES {
                variants.extend(run_program::<WhirBits>(program, log_T, mode));
                variants.extend(run_program::<TransparentBits>(program, log_T, mode));
            }
        }
    }
    variants.extend(run_program::<TransparentBits>(
        Program::CountingLoopPanics,
        6,
        ProgramMode::Committed,
    ));
    // The source tracer rejects executing `ecall`.
    assert_eq!(
        variants,
        Configuration::default()
            .variants()
            .filter(|&variant| variant != Variant::ECALL)
            .collect()
    );
}

fn forced_selection<const JOIN: bool>(program: Program, log_T: u8) {
    let Run {
        preprocessing,
        prover,
        ..
    } = roundtrip::<SelectedWhirBits<JOIN>>(program, log_T, ProgramMode::Committed);
    assert_eq!(prover.label_count(b"binary-jolt/whir-join/v3"), 0);
    let selection = SelectedWhirBits::<JOIN>::selection(
        BitsGeometry {
            log_rows: usize::from(log_T),
        },
        preprocessing.program().metadata().geometry,
        preprocessing.registered_parameters().unwrap(),
    )
    .unwrap();
    assert_eq!(matches!(selection, Selection::Join(_)), JOIN);
}

// keep: (a) the joined and the separate static openings both round-trip
#[test]
fn forced_join_and_fallback_roundtrip_for_every_program_and_size() {
    for program in PROGRAMS {
        for log_T in [6, 8, 10] {
            forced_selection::<true>(program, log_T);
            forced_selection::<false>(program, log_T);
        }
    }
}

// keep: (e) a run ending at `jolt.success` proves under panic bit 0 and one ending at
// `ebreak` under panic bit 1. The verifier rejects each proof under the
// opposite bit, the checked prover refuses that bit, and the verifier rejects
// a proof made under it
#[test]
fn opposite_panic_bit_is_rejected() {
    let backend = BinaryJoltBackend::optimized();
    for mode in MODES {
        for program in [Program::CountingLoop, Program::CountingLoopPanics] {
            let case = format!("{} {mode:?}", program.name());
            let (statement, preprocessing, witness) = support::program_fixture_in(program, 8, mode);
            assert_eq!(
                statement.device.panic,
                matches!(program, Program::CountingLoopPanics)
            );
            let proof =
                prove::<TransparentBits>(&preprocessing, &statement, &witness, &backend).unwrap();
            verify(request(&preprocessing, &statement, &proof)).unwrap();

            let halt = witness.final_pc();
            let mut flipped = statement.clone();
            flipped.device.panic ^= true;
            let error = verify(request(&preprocessing, &flipped, &proof)).unwrap_err();
            assert!(
                matches!(
                    error,
                    BinaryJoltVerifierError::Batch {
                        batch: "spartan.outer",
                        ..
                    }
                ),
                "{case}: {error:?}"
            );
            let error =
                replay_bytes::<RegrindingTranscript, _>(request(&preprocessing, &flipped, &proof))
                    .map(drop)
                    .unwrap_err();
            assert!(
                matches!(
                    &error,
                    BinaryJoltVerifierError::Batch { batch: "spartan.outer", source }
                        if matches!(**source, BinaryJoltVerifierError::TerminalMismatch {
                            batch: "spartan.outer"
                        })
                ),
                "{case}: {error:?}"
            );
            let prove_flipped =
                || prove::<TransparentBits>(&preprocessing, &flipped, &witness, &backend);
            assert!(
                matches!(
                    prove_flipped(),
                    Err(BinaryJoltProverError::Verifier(
                        BinaryJoltVerifierError::FinalPcNotHalt { final_pc }
                    )) if final_pc == halt
                ),
                "{case}"
            );
            let proof =
                crate::forged::nonhalt_through_bytecode(&preprocessing, &flipped, &witness, None);
            let error = verify(request(&preprocessing, &flipped, &proof)).unwrap_err();
            let BinaryJoltVerifierError::Batch {
                batch: "memory.bytecode",
                source,
            } = &error
            else {
                panic!("{case}: {error:?}");
            };
            let rejected = match mode {
                ProgramMode::Public => matches!(
                    source.as_ref(),
                    BinaryJoltVerifierError::FinalPcNotHalt { final_pc } if *final_pc == halt
                ),
                ProgramMode::Committed => matches!(
                    source.as_ref(),
                    BinaryJoltVerifierError::TerminalMismatch {
                        batch: "memory.bytecode"
                    }
                ),
            };
            assert!(rejected, "{case}: {error:?}");
        }
    }
}
