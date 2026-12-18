//! Negative-control runner verifying structured rejection cases against honest baselines.

use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_prover::{backend::BinaryJoltBackend, error::BinaryJoltProverError, prover::prove};
use binary_jolt_verifier::{
    admission::{
        descriptor::{rows, DomainError},
        Admission, DescriptorPolicy,
    },
    advice::{AdviceError, AdvicePolicy},
    continuation::{Continuation, Role},
    error::{BinaryJoltVerifierError, ProofDecodeError},
    format::{FormatError, ProofKind},
    hash_suite::HashSuite,
    join::{compose, ChunkProof, ExecutionStatement, FlatDecoded, JoinError, NoObserver},
    proof::inspect,
    snapshot::SnapshotIdentity,
    verifier::{verify, ByteAdmission, Chunk, Single, VerifyRequest},
    whir::WhirBits,
};

use crate::{
    execute,
    matrix::{MatrixCell, NegativeControl, Route},
    prepare, stream,
};

#[path = "programs.rs"]
mod programs;
#[path = "negative/protected_write.rs"]
mod protected_write;

const CHUNK_ROLES: &[Role] = &[Role::First, Role::Middle, Role::Last];

pub fn run_negative(cell: &MatrixCell, control: NegativeControl) {
    match control {
        NegativeControl::CorruptOutputStatement => run_corrupt_output(cell),
        NegativeControl::CorruptProofPayload => run_corrupt_payload(cell),
        NegativeControl::WrongProgramMode => run_wrong_program_mode(cell),
        NegativeControl::WrongRouteRole => run_wrong_route_role(cell),
        NegativeControl::AdvicePolicyViolation => run_advice_policy_violation(cell),
        NegativeControl::MissingAdvisedExecution => run_missing_advised_execution(cell),
        NegativeControl::WrongConfigurationAdmission => run_wrong_configuration(cell),
        NegativeControl::TruncatedProof => run_truncated_proof(cell),
        NegativeControl::CorruptContinuationSnapshot => run_corrupt_continuation_snapshot(cell),
        NegativeControl::ForeignHashSuite => run_foreign_hash_suite(cell),
        NegativeControl::StreamFlips(shape) => stream::run_flips(cell, shape),
    }
}

fn run_corrupt_output(cell: &MatrixCell) {
    let fixture = prepare::prepare_single(cell);
    let proof = execute::prove_single(&fixture, 1);
    execute::verify_single_positive(&fixture, &proof, cell.id);

    let mut mutated = fixture.statement.clone();
    if let Some(first) = mutated.device.outputs.first_mut() {
        *first ^= 1;
    } else {
        mutated.device.panic ^= true;
    }
    let error = verify(VerifyRequest::bytes(
        fixture.preprocessing.verifier(),
        &mutated,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .expect_err("corrupted output statement must reject");
    assert!(
        matches!(
            error,
            BinaryJoltVerifierError::Batch { .. } | BinaryJoltVerifierError::Grinding(_)
        ),
        "cell {}: unexpected error for corrupted output: {error:?}",
        cell.id
    );
}

fn run_corrupt_payload(cell: &MatrixCell) {
    let fixture = prepare::prepare_single(cell);
    let proof = execute::prove_single(&fixture, 1);
    execute::verify_single_positive(&fixture, &proof, cell.id);

    let header = inspect(&proof, fixture.preprocessing.verifier(), &fixture.statement).unwrap();
    let mut mutated = proof.clone();
    let flip_at = usize::midpoint(header.body_offset(), mutated.len());
    mutated[flip_at] ^= 1;
    let error = verify(VerifyRequest::bytes(
        fixture.preprocessing.verifier(),
        &fixture.statement,
        &mutated,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .expect_err("corrupted proof payload must reject");
    assert!(
        matches!(
            error,
            BinaryJoltVerifierError::Batch { .. }
                | BinaryJoltVerifierError::Grinding(_)
                | BinaryJoltVerifierError::Opening(_)
                | BinaryJoltVerifierError::ProofDecode(_)
                | BinaryJoltVerifierError::Wire { .. }
        ),
        "cell {}: unexpected error class for payload flip: {error:?}",
        cell.id
    );
}

fn run_wrong_program_mode(cell: &MatrixCell) {
    let fixture = prepare::prepare_single(cell);
    let proof = execute::prove_single(&fixture, 1);
    execute::verify_single_positive(&fixture, &proof, cell.id);

    let opposite = prepare::opposite_mode_preprocessing(&fixture.preprocessing);
    let error = verify(VerifyRequest::bytes(
        opposite.verifier(),
        &fixture.statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .expect_err("opposite ProgramMode verifier must reject");
    assert!(
        matches!(
            error,
            BinaryJoltVerifierError::ProofDecode(ProofDecodeError::Descriptor(
                DomainError::Context("header registration")
            ))
        ),
        "cell {}: expected registration mismatch, got {error:?}",
        cell.id
    );
}

fn run_wrong_route_role(cell: &MatrixCell) {
    match cell.route {
        Route::Public | Route::Committed => {
            let fixture = prepare::prepare_single(cell);
            let proof = execute::prove_single(&fixture, 1);
            execute::verify_single_positive(&fixture, &proof, cell.id);

            let entry_pc = fixture.preprocessing.program().metadata().entry_pc;
            let mut wrong_role = fixture.statement.clone();
            wrong_role.continuation = Some(Continuation::First {
                pc_in: entry_pc,
                t_c: fixture.witness.cycle_count() as u64,
                pc_out: fixture.witness.final_pc(),
                r_out: vec![0; 32],
                snapshot_out: SnapshotIdentity::new(5, [0u8; 32], None).unwrap(),
            });
            let error = verify(VerifyRequest::chunk_bytes(
                fixture.preprocessing.verifier(),
                &wrong_role,
                &proof,
                Chunk::default(),
            ))
            .err()
            .expect("single proof verified under Continuation::First role must reject");
            assert!(
                matches!(
                    error,
                    BinaryJoltVerifierError::ProofDecode(_)
                        | BinaryJoltVerifierError::ProofShape(_)
                        | BinaryJoltVerifierError::ContinuationShape
                        | BinaryJoltVerifierError::ContinuationStatement { .. }
                        | BinaryJoltVerifierError::ContinuationUncertified
                        | BinaryJoltVerifierError::ContinuationRequiresJoin
                        | BinaryJoltVerifierError::Descriptor(_)
                        | BinaryJoltVerifierError::Batch { .. }
                        | BinaryJoltVerifierError::Grinding(_)
                ),
                "cell {}: unexpected single-as-chunk error: {error:?}",
                cell.id
            );
        }
        Route::ContinuationChunks { .. } => {
            let fixture = prepare::prepare_continuation(cell);
            let run = execute::prove_continuation(&fixture, 1);
            execute::verify_continuation_positive(&fixture, &run, CHUNK_ROLES, cell.id);

            for (idx, chunk) in run.chunks.iter().enumerate() {
                let error = verify(VerifyRequest::bytes(
                    fixture.preprocessing.verifier(),
                    &chunk.statement,
                    &chunk.proof,
                    ByteAdmission::Execution,
                    Single::default(),
                ))
                .expect_err("chunk proof verified as single must reject");
                assert!(
                    matches!(
                        error,
                        BinaryJoltVerifierError::ProofDecode(_)
                            | BinaryJoltVerifierError::ContinuationShape
                            | BinaryJoltVerifierError::ContinuationStatement { .. }
                            | BinaryJoltVerifierError::ContinuationRequiresJoin
                            | BinaryJoltVerifierError::Descriptor(_)
                    ),
                    "cell {}: unexpected chunk-as-single error at chunk {idx}: {error:?}",
                    cell.id
                );
            }
        }
        other => panic!(
            "cell {}: WrongRouteRole not applicable to route {other:?}",
            cell.id
        ),
    }
}

fn run_advice_policy_violation(cell: &MatrixCell) {
    let fixture = prepare::prepare_single(cell);
    let prove_error = prove::<WhirBits>(
        &fixture.preprocessing,
        &fixture.statement,
        &fixture.witness,
        &BinaryJoltBackend::optimized(),
    )
    .expect_err("unadvised prove on advised fixture must reject");
    assert!(
        matches!(
            prove_error,
            BinaryJoltProverError::Advice(AdviceError::Required)
        ),
        "cell {}: expected AdviceError::Required, got {prove_error:?}",
        cell.id
    );

    let proof = execute::prove_single(&fixture, 1);
    execute::verify_single_positive(&fixture, &proof, cell.id);

    let verify_error = verify(VerifyRequest::bytes(
        fixture.preprocessing.verifier(),
        &fixture.statement,
        &proof,
        ByteAdmission::Execution,
        Single(AdvicePolicy::Forbid),
    ))
    .expect_err("advised single verified under AdvicePolicy::Forbid must reject");
    assert!(
        advised_kind_disallowed(&verify_error),
        "cell {}: expected forbidden advice rejection, got {verify_error:?}",
        cell.id
    );
}

fn run_missing_advised_execution(cell: &MatrixCell) {
    let fixture = prepare::prepare_advised_chunks(cell);
    let run = execute::prove_advised_chunks(&fixture, 1);
    execute::verify_advised_chunks_positive(&fixture, &run, CHUNK_ROLES, cell.id);

    let verifier = fixture.preprocessing.verifier();
    for (idx, chunk) in run.chunks.iter().enumerate() {
        let error = verify(VerifyRequest::chunk_bytes(
            verifier,
            &chunk.statement,
            &chunk.proof,
            Chunk(None),
        ))
        .err()
        .unwrap_or_else(|| {
            panic!(
                "cell {}: advised chunk {idx} verified without CheckedAdvisedExecution",
                cell.id
            )
        });
        assert!(
            advised_kind_disallowed(&error),
            "cell {}: unexpected missing-advice error on chunk {idx}: {error:?}",
            cell.id
        );
    }

    let compose_error = compose(
        FlatDecoded {
            preprocessing: verifier,
            execution: &ExecutionStatement {
                statement: fixture.statement.clone(),
                n_max: fixture.max_chunks,
            },
            chunks: &run.chunks,
            certificates: &run.certificates,
            policy: AdvicePolicy::Forbid,
            expected_halt_pc: None,
        },
        NoObserver,
    )
    .expect_err("advised continuation composed under AdvicePolicy::Forbid must reject");
    assert!(
        matches!(&compose_error, JoinError::Chunk { chunk: 0, source } if advised_kind_disallowed(source)),
        "cell {}: expected chunk 0 to reject forbidden advice, got {compose_error:?}",
        cell.id
    );
}

/// A verifier that forbids advice rejects the advised kind byte before it
/// reads any advice.
fn advised_kind_disallowed(error: &BinaryJoltVerifierError) -> bool {
    matches!(
        error,
        BinaryJoltVerifierError::ProofDecode(ProofDecodeError::Format(
            FormatError::DisallowedKind(kind)
        )) if *kind == ProofKind::Advised as u8
    )
}

fn run_wrong_configuration(cell: &MatrixCell) {
    let fixture = prepare::prepare_single(cell);
    let proof = execute::prove_single(&fixture, 1);
    execute::verify_single_positive(&fixture, &proof, cell.id);

    let same_kind_alt = if cell.configuration.m() {
        Configuration::RV64I.with(Addon::M).with(Addon::Zicclsm)
    } else {
        Configuration::RV64I.with(Addon::Zicclsm)
    };
    let foreign_cfg = if cell.configuration == same_kind_alt {
        if cell.configuration.m() {
            Configuration::RV64I.with(Addon::M).with(Addon::Zbc)
        } else {
            Configuration::RV64I.with(Addon::Zbc)
        }
    } else {
        same_kind_alt
    };
    let foreign = prepare::foreign_configuration_preprocessing(
        foreign_cfg,
        fixture.preprocessing.verifier().config().program,
    );
    let error = verify(VerifyRequest::bytes(
        foreign.verifier(),
        &fixture.statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .expect_err("foreign configuration admission must reject");
    assert!(
        matches!(
            error,
            BinaryJoltVerifierError::ProofDecode(ProofDecodeError::Descriptor(
                DomainError::Context("header registration")
            ))
        ),
        "cell {}: expected registration mismatch, got {error:?}",
        cell.id
    );
}

fn run_truncated_proof(cell: &MatrixCell) {
    let fixture = prepare::prepare_single(cell);
    let proof = execute::prove_single(&fixture, 1);
    execute::verify_single_positive(&fixture, &proof, cell.id);

    let truncated = &proof[..proof.len() / 2];
    let error = verify(VerifyRequest::bytes(
        fixture.preprocessing.verifier(),
        &fixture.statement,
        truncated,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .expect_err("truncated proof must reject");
    assert!(
        matches!(
            error,
            BinaryJoltVerifierError::ProofDecode(_) | BinaryJoltVerifierError::Wire { .. }
        ),
        "cell {}: expected decode/wire rejection for truncation, got {error:?}",
        cell.id
    );
}

fn run_foreign_hash_suite(cell: &MatrixCell) {
    let runs = HashSuite::ALL.map(|suite| {
        let row = rows::fixture_for(cell.configuration, 1, suite).unwrap();
        let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
        let fixture = prepare::prepare_configured(cell, &admission);
        assert_eq!(fixture.preprocessing.hash_suite(), suite);
        let proof = execute::prove_single(&fixture, 4);
        execute::verify_single_positive(&fixture, &proof, cell.id);
        (fixture, proof)
    });
    let [sha3, keccak] = &runs;
    assert_ne!(sha3.1, keccak.1);
    for ((verifier, _), (prover, proof)) in [(sha3, keccak), (keccak, sha3)] {
        assert!(verify(VerifyRequest::bytes(
            verifier.preprocessing.verifier(),
            &prover.statement,
            proof,
            ByteAdmission::Execution,
            Single::default(),
        ))
        .is_err());
    }
}

fn run_corrupt_continuation_snapshot(cell: &MatrixCell) {
    let fixture = prepare::prepare_continuation(cell);
    let run = execute::prove_continuation(&fixture, 1);
    execute::verify_continuation_positive(&fixture, &run, CHUNK_ROLES, cell.id);

    let mut mutated_chunks: Vec<_> = run
        .chunks
        .iter()
        .map(|chunk| ChunkProof {
            statement: chunk.statement.clone(),
            proof: chunk.proof.clone(),
        })
        .collect();
    let middle = &mut mutated_chunks[1];
    match middle.statement.continuation.as_mut().unwrap() {
        Continuation::Middle { snapshot_in, .. } => {
            *snapshot_in = flip_snapshot_root(snapshot_in);
        }
        other => panic!(
            "cell {}: expected Middle chunk at index 1, got {other:?}",
            cell.id
        ),
    }

    let chunk_error = verify(VerifyRequest::chunk_bytes(
        fixture.preprocessing.verifier(),
        &middle.statement,
        &middle.proof,
        Chunk::default(),
    ))
    .err()
    .expect("corrupted incoming snapshot root must reject chunk verification");
    assert!(
        matches!(
            chunk_error,
            BinaryJoltVerifierError::Batch { .. } | BinaryJoltVerifierError::Grinding(_)
        ),
        "cell {}: unexpected chunk snapshot error: {chunk_error:?}",
        cell.id
    );

    let compose_error = compose(
        FlatDecoded::new(
            fixture.preprocessing.verifier(),
            &ExecutionStatement {
                statement: fixture.statement.clone(),
                n_max: mutated_chunks.len() as u32,
            },
            &mutated_chunks,
            &run.certificates,
        ),
        NoObserver,
    )
    .expect_err("corrupted snapshot seam must reject composition");
    assert!(
        matches!(compose_error, JoinError::Seam { cut: 1 }),
        "cell {}: expected JoinError::Seam {{ cut: 1 }}, got {compose_error:?}",
        cell.id
    );
}

fn flip_snapshot_root(snapshot: &SnapshotIdentity) -> SnapshotIdentity {
    let mut root = snapshot.root();
    root[0] ^= 1;
    SnapshotIdentity::new(snapshot.n(), root, snapshot.samples()).unwrap()
}
