//! CPU registry rejection and preparation contracts.

use crate::support::{
    self, narrow, ProvingFailure, ProvingFailureFixture, RecordedTranscript, PROVING_FAILURES,
};
use binary_jolt_prover::state::BinaryProofState;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    commitment::transparent::TransparentBits,
    error::BinaryJoltProverError,
    optimized::{routers::RouterCycleVariantPrepare, tail::BytecodeReadCyclePrepare},
    prover::prove_with_transcript,
};
use binary_jolt_verifier::points::{equality_table, PointsError};
use binary_jolt_verifier::{
    error::BinaryJoltVerifierError,
    grinding::GrindingError,
    verifier::{replay_bytes, ByteAdmission, Single, VerifyRequest},
};
use jolt_field::F128;
use jolt_kernels::{KernelError, LifecycleViolation, PrepareKernelWithPlane, ProverInputs};
use jolt_prover::ProverError;
use jolt_sumcheck::SumcheckError;
use jolt_verifier::error::VerifierError;

fn failed_round(case: ProvingFailure, error: BinaryJoltProverError, expected_batch: &str) {
    let BinaryJoltProverError::Batch { batch, source } = error else {
        panic!("{case:?}: expected batch {expected_batch} rejection, found {error:?}");
    };
    assert_eq!(batch, expected_batch, "{case:?}: {source:?}");
    let BinaryJoltProverError::Prover(ProverError::Sumcheck(SumcheckError::RoundCheckFailed {
        round,
        ..
    })) = *source
    else {
        panic!("{case:?}: expected RoundCheckFailed in batch {batch}, found {source:?}");
    };
    assert_eq!(round, 0, "{case:?}: round in batch {batch}");
}

// keep: (e) a wrong output or entry fails in the prover and in the verifier
#[test]
fn optimized_rejects_the_same_public_statement_failures() {
    let optimized = BinaryJoltBackend::optimized();
    for case in PROVING_FAILURES {
        let ProvingFailureFixture {
            statement,
            changed,
            changed_verifier,
            verifier: preprocessing,
            witness,
            expected_batch,
        } = support::proving_failure_fixture(case);
        let prove_recorded = |preprocessing, statement| {
            prove_with_transcript::<TransparentBits, RecordedTranscript>(
                preprocessing,
                statement,
                &witness,
                &optimized,
            )
        };
        let (proof, _) = prove_recorded(&preprocessing, &statement).unwrap_or_else(|error| {
            panic!("{case:?}: original statement failed to prove: {error:?}")
        });
        let preprocessing = changed_verifier.as_ref().unwrap_or(&preprocessing);
        let error = prove_recorded(preprocessing, &changed)
            .err()
            .unwrap_or_else(|| panic!("{case:?}: recorded proving accepted the change"));
        failed_round(case, error, expected_batch);

        let error = replay_bytes::<RecordedTranscript, _>(VerifyRequest::bytes(
            preprocessing.verifier(),
            &changed,
            &proof,
            ByteAdmission::Execution,
            Single::default(),
        ))
        .err()
        .unwrap_or_else(|| panic!("{case:?}: recorded verification accepted the change"));
        assert!(
            matches!(
                error,
                BinaryJoltVerifierError::Batch { batch: "spartan.outer", ref source }
                    if matches!(source.as_ref(), BinaryJoltVerifierError::Grinding(
                        GrindingError::PredicateFailed { site: 0 }
                    )) || matches!(source.as_ref(), BinaryJoltVerifierError::Verifier(
                        VerifierError::StageClaimSumcheckFailed { stage, reason }
                    ) if stage == "spartan.outer" && reason == "round 0: proof of work rejected")
            ),
            "{case:?}: expected spartan.outer to reject the change: {error:?}"
        );
    }
}

// keep: (a) each group member is prepared once, in either batch order
#[test]
fn prepare_rejects_taken_members_and_accepts_tail_first_source() {
    let (statement, preprocessing, witness) = support::separating_fixture();
    let reference = support::reference_batches(&statement, &preprocessing, &witness);
    let router = &reference.router_cycles.inputs;
    let tail = &reference.reduce_cycles.inputs;
    let router_challenges = router
        .batch
        .draw_challenges(&mut reference.router_cycles.transcript.fork())
        .unwrap();
    let tail_challenges = tail
        .batch
        .draw_challenges(&mut reference.reduce_cycles.transcript.fork())
        .unwrap();
    let router_inputs = || ProverInputs {
        relation: &router.batch.variant,
        claims: &router.claims.variant,
        points: &router.points.variant,
        challenges: &router_challenges.variant,
    };
    let chunk_inputs = || ProverInputs {
        relation: &tail.batch.bytecode_read_cycle,
        claims: &tail.claims.bytecode_read_cycle,
        points: &tail.points.bytecode_read_cycle,
        challenges: &tail_challenges.bytecode_read_cycle,
    };

    let mut router_session = BinaryProofState::for_witness(narrow(&witness)).unwrap();
    let _router = RouterCycleVariantPrepare
        .prepare_with_plane(
            &mut router_session,
            narrow(&witness).plane_view(),
            router_inputs(),
        )
        .unwrap();
    assert!(matches!(
        RouterCycleVariantPrepare.prepare_with_plane(
            &mut router_session,
            narrow(&witness).plane_view(),
            router_inputs()
        ),
        Err(KernelError::Lifecycle {
            resource: "router member",
            violation: LifecycleViolation::AlreadyTaken,
        })
    ));

    let mut chunk_session = BinaryProofState::for_witness(narrow(&witness)).unwrap();
    let _chunk = BytecodeReadCyclePrepare
        .prepare_with_plane(
            &mut chunk_session,
            narrow(&witness).plane_view(),
            chunk_inputs(),
        )
        .unwrap();
    assert!(matches!(
        BytecodeReadCyclePrepare.prepare_with_plane(
            &mut chunk_session,
            narrow(&witness).plane_view(),
            chunk_inputs()
        ),
        Err(KernelError::Lifecycle {
            resource: "bytecode chunk group",
            violation: LifecycleViolation::AlreadyTaken,
        })
    ));

    let mut tail_session = BinaryProofState::for_witness(narrow(&witness)).unwrap();
    let _tail = BytecodeReadCyclePrepare
        .prepare_with_plane(
            &mut tail_session,
            narrow(&witness).plane_view(),
            chunk_inputs(),
        )
        .unwrap();
    let _router = RouterCycleVariantPrepare
        .prepare_with_plane(
            &mut tail_session,
            narrow(&witness).plane_view(),
            router_inputs(),
        )
        .unwrap();
}

// keep: (b) the record equality table rejects both byte and index overflow
#[test]
fn optimized_link_rejects_unrepresentable_record_points() {
    let maximum = usize::BITS as usize - 1;
    for (variables, expected) in [
        (maximum, PointsError::Allocation { variables: maximum }),
        (
            maximum + 1,
            PointsError::Dimension {
                expected: maximum,
                actual: maximum + 1,
            },
        ),
    ] {
        let point = vec![F128::from_raw(0); variables];
        assert_eq!(equality_table(&point), Err(expected));
    }
}
