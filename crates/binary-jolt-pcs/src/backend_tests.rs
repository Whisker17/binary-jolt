#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests assert valid commit shapes"
)]

use super::test_support::{BackendOracle, Definition, Effect, Fault, Forward, Gather};
use super::{
    BackendCommitCommands, CheckedCommitShape, CommitBackend, CommitPlan, LevelZeroOracle,
    LevelZeroQueries, OwnedCommitInput, PcsExecutionError,
};
use crate::commit::{
    commit_backend_oracle_with_backend, commit_backend_oracle_with_input, commit_static,
    commit_with_backend, commit_with_backend_schedule, commit_with_parameters, commit_with_plan,
};
use crate::open::test_support::{Claim, Recorded, RecordedExt, Words};
use crate::open::{open, open_backend_oracle, open_committed, open_committed_backend_oracle};
use crate::query::LevelZeroQueryRequest;
use binary_jolt_verifier::transcript::PreparedTranscript;
use binary_jolt_verifier::{
    commitment::{BitsGeometry, StaticGeometry, StaticOpening},
    whir::{
        code::DomainTable,
        error::{WhirError, WhirPart},
        params::{ParameterSet, Queries, Schedule, TraceOpening},
        wire::{WhirCommitment, WhirOpeningProof},
    },
};
use jolt_field::{Zero, F128};
use jolt_transcript::TranscriptEvent;
use sha3::{Digest as _, Sha3_256};
use std::{error::Error, sync::Arc};

#[cfg(feature = "test-utils")]
use super::test_support::Retained;
#[cfg(feature = "test-utils")]
use crate::{
    commit::BackendProverState,
    open::{
        join_tests::{production_join_fixture, Fixture},
        open_committed_backend_oracle_with_selection,
    },
};
#[cfg(feature = "test-utils")]
use binary_jolt_transcript::{trace_permutations, ScriptedLaneInspection};
#[cfg(feature = "test-utils")]
use binary_jolt_verifier::{
    grinding::GrindBits,
    whir::{error::WhirPhase, join::CommittedOpeningProof, join_schedule::Selection},
};

const NO_EVENTS: [TranscriptEvent<F128>; 0] = [];

fn rows(t: usize) -> Arc<[[u64; 4]]> {
    Words(0x5f31_9a0c_d1e2_7b44).rows(t)
}

fn plan(t: usize) -> CommitPlan {
    let geometry = BitsGeometry { log_rows: t };
    CommitPlan::trace(geometry, ParameterSet::default(), TraceOpening::Public).unwrap()
}

/// An arbitrary claim over `2^t` rows: the prover needs no consistent claim
/// to produce comparable proofs.
fn claim(t: usize) -> Claim {
    let mut rng = Words(0x41c6_4e6d_3039_9b1f);
    Claim {
        row: rng.elements(t),
        column: rng.elements(8),
        values: rng.elements(256),
    }
}

/// Commits and opens [`rows`] at [`claim`] on the host under `plan`.
fn host_opening<T: PreparedTranscript>(
    plan: CommitPlan,
    transcript: &mut T,
) -> (WhirCommitment, WhirOpeningProof) {
    let t = plan.geometry().log_rows;
    let (commitment, state) = commit_with_plan(plan, &rows(t), transcript).unwrap();
    let proof = open(state, &claim(t).opening(), transcript).unwrap();
    (commitment, proof)
}

fn run(effect: Effect, t: usize) -> (Result<(), PcsExecutionError<Fault>>, Definition, Recorded) {
    let mut backend = Definition {
        effect,
        ..Definition::default()
    };
    let mut transcript = Recorded::new(b"backend");
    let result = commit_with_backend(
        &mut backend,
        BitsGeometry { log_rows: t },
        ParameterSet::default(),
        &rows(t),
        &mut transcript,
    )
    .map(|_| ());
    (result, backend, transcript)
}

// keep: (e) backend rejects malformed output before transcript writes
#[test]
fn backend_output_lengths_are_checked_before_the_transcript() {
    let plan = plan(7);
    let input = OwnedCommitInput::new(plan, &rows(7)).unwrap();
    assert_eq!(
        (input.codeword_len(), input.node_count()),
        (16 * 32, 2 * 16 - 1)
    );
    for (effect, part, expected) in [
        (
            Effect::ShortCodeword,
            WhirPart::Leaves,
            input.codeword_len(),
        ),
        (Effect::ShortNodes, WhirPart::Digests, input.node_count()),
    ] {
        let (result, backend, transcript) = run(effect, 7);
        let Err(PcsExecutionError::Protocol(error)) = result else {
            panic!("short output must be a protocol error")
        };
        assert_eq!(
            error,
            WhirError::Shape {
                part,
                expected,
                actual: expected - 1
            }
        );
        assert_eq!(backend.requests, 1);
        assert_eq!(transcript.events(), NO_EVENTS);
    }
}
// keep: (e) row-backed commitment rejects inconsistent row counts
#[test]
fn rowless_commit_shapes_match_row_based_planning() {
    for id in [1, 4] {
        let parameters = ParameterSet::new(id).unwrap();
        for log_rows in [7, 8, 12, 16] {
            let geometry = BitsGeometry { log_rows };
            let shape =
                CheckedCommitShape::trace(geometry, parameters, TraceOpening::Public).unwrap();
            let rows = rows(log_rows);
            let row_based =
                OwnedCommitInput::trace(geometry, parameters, TraceOpening::Public, &rows).unwrap();
            let row_shape = row_based.shape();
            assert_eq!(
                format!("{:?}", shape.plan()),
                format!("{:?}", row_shape.plan())
            );
            assert_eq!(shape.codeword_len(), row_shape.codeword_len());
            assert_eq!(shape.node_count(), row_shape.node_count());
            assert_eq!(shape.query_capacity(), row_shape.query_capacity());
            assert_eq!(
                shape.encoder().unwrap().layer_bases().unwrap(),
                row_shape.encoder().unwrap().layer_bases().unwrap()
            );
            let attached = shape.clone().attach_rows(&rows).unwrap();
            let other = shape.clone().attach_rows(&rows).unwrap();
            assert!(!attached
                .binding()
                .oracle_binding()
                .is(&other.binding().oracle_binding()));
            assert!(Arc::ptr_eq(attached.checked.rows.host().unwrap(), &rows));
            let short: Arc<[[u64; 4]]> = rows[..rows.len() - 1].into();
            let error = shape.attach_rows(&short).err().unwrap();
            assert!(
                matches!(error, WhirError::Shape { part: WhirPart::Rows, expected, actual } if expected == rows.len() && actual == rows.len() - 1)
            );
        }
    }
}

// keep: (e) rowless commitment rejects invalid domains
#[test]
fn rowless_commit_shape_preserves_domain_failure() {
    let geometry = BitsGeometry { log_rows: 7 };
    let schedule = Schedule::from_levels(geometry, &[(5, 3, 33, Queries::All, None)]).unwrap();
    let plan = CommitPlan::with_schedule(geometry, schedule).unwrap();
    let shape_error = CheckedCommitShape::new(plan.clone()).err().unwrap();
    let row_error = OwnedCommitInput::new(plan, &rows(7)).err().unwrap();
    assert_eq!(shape_error.to_string(), row_error.to_string());
    assert!(matches!(
        shape_error,
        WhirError::Shape {
            part: WhirPart::Levels,
            expected: 32,
            actual: 33
        }
    ));
}

// keep: (e) commitment rejects mismatched rows before backend effects
#[test]
fn row_count_fails_before_the_backend_sees_the_input() {
    let mut backend = Definition::default();
    let error = commit_with_backend(
        &mut backend,
        BitsGeometry { log_rows: 8 },
        ParameterSet::default(),
        &rows(7),
        &mut Recorded::new(b"backend"),
    )
    .err()
    .unwrap();
    assert!(matches!(
        error,
        PcsExecutionError::Protocol(WhirError::Shape {
            part: WhirPart::Rows,
            expected: 256,
            actual: 128
        })
    ));
    assert!(backend.binding.is_none());
}

/// The canonical row and domain errors of an explicit schedule precede the
/// backend: these shapes pass the schedule and row-geometry checks. A
/// level-zero code exponent at the machine width keeps the domain's error, or
/// the rows' with too few rows, ahead of its query capacity's `2^d` leaves.
// keep: (e) commitment rejects malformed schedule domains
#[test]
fn malformed_schedule_domains_fail_before_the_backend_sees_the_input() {
    let level = |c, d| (8 - c, c, d, Queries::All, None);
    for (log_rows, levels, expected) in [
        (7, vec![level(3, 2)], (WhirPart::Levels, 2, 3)),
        (7, vec![level(3, 33)], (WhirPart::Levels, 32, 33)),
        (
            7,
            vec![level(3, 4), (1, 2, 5, Queries::All, None)],
            (WhirPart::Levels, 4, 5),
        ),
        (6, vec![level(3, 2)], (WhirPart::Rows, 128, 64)),
        (7, vec![level(3, 64)], (WhirPart::Levels, 32, 64)),
        (6, vec![level(3, 64)], (WhirPart::Rows, 128, 64)),
    ] {
        let schedule = Schedule::from_levels(BitsGeometry { log_rows: 7 }, &levels).unwrap();
        let mut backend = Definition::default();
        let mut transcript = Recorded::new(b"backend");
        let error = commit_with_backend_schedule(
            &mut backend,
            BitsGeometry { log_rows: 7 },
            schedule,
            &rows(log_rows),
            &mut transcript,
        )
        .err()
        .unwrap();
        let (part, expected, actual) = expected;
        assert!(
            matches!(
                error,
                PcsExecutionError::Protocol(WhirError::Shape { part: p, expected: e, actual: a })
                    if p == part && e == expected && a == actual
            ),
            "{error}"
        );
        assert!(backend.binding.is_none());
        assert_eq!(transcript.events(), NO_EVENTS);
    }
}
// keep: (e) commitment propagates backend and cleanup failures
#[test]
fn backend_and_cleanup_faults_keep_their_sources() {
    let (result, backend, transcript) = run(Effect::EncodeFails, 7);
    let error = result.unwrap_err();
    assert!(matches!(error, PcsExecutionError::Backend(Fault("encode"))));
    assert_eq!(error.source().unwrap().to_string(), "encode");
    assert_eq!(backend.requests, 1);
    assert_eq!(transcript.events(), NO_EVENTS);
    let (result, _, _) = run(Effect::CleanupFails, 7);
    let error = result.unwrap_err();
    let PcsExecutionError::Cleanup { original, cleanup } = &error else {
        panic!("cleanup after a failed encode keeps both faults")
    };
    assert!(matches!(
        **original,
        PcsExecutionError::Backend(Fault("encode"))
    ));
    assert_eq!(cleanup, &Fault("cleanup"));
    let source = error.source().unwrap();
    assert_eq!(source.to_string(), original.to_string());
    assert_eq!(source.source().unwrap().to_string(), "encode");
    assert_eq!(
        error.to_string(),
        "WHIR backend error: encode; cleanup also failed: cleanup"
    );
}

// keep: (e) commit requests reject foreign input bindings
#[test]
fn a_request_binds_only_its_own_input() {
    let plan = plan(7);
    let rows = rows(7);
    let first = OwnedCommitInput::new(plan.clone(), &rows).unwrap();
    let second = OwnedCommitInput::new(plan, &rows).unwrap();
    let other = second.binding();
    let own = first.binding();
    let (request, _) = first.issue();
    assert!(request.is_for(&own));
    assert!(!request.is_for(&other));
}

// keep: (c) additive transform twiddle decomposition
#[test]
fn layer_bases_sum_to_the_run_twiddles() {
    let plan = plan(10);
    let input = OwnedCommitInput::new(plan.clone(), &rows(10)).unwrap();
    let (request, _) = input.issue();
    let bases = request.layer_bases().unwrap();
    let (c, d) = (plan.message_log(), plan.code_log());
    let table = DomainTable::<F128>::new(c, d).unwrap();
    assert_eq!(bases.len(), c);
    for (layer, basis) in bases.iter().enumerate() {
        assert_eq!(basis.len(), d - layer - 1);
        for run in 0..1u32 << (d - layer - 1) {
            let sum = basis
                .iter()
                .enumerate()
                .filter(|(bit, _)| run >> bit & 1 == 1)
                .fold(F128::from_raw(0), |sum, (_, value)| sum + *value);
            assert_eq!(sum, table.w_hat(layer, run << (layer + 1)));
        }
    }
}

fn backend_oracle_open(
    backend: &mut Forward<BackendOracle>,
    t: usize,
    opening_t: usize,
) -> (
    Result<(WhirCommitment, WhirOpeningProof), PcsExecutionError<Fault>>,
    Recorded,
) {
    let mut transcript = Recorded::new(b"resident");
    let committed = commit_backend_oracle_with_backend(
        backend,
        BitsGeometry { log_rows: t },
        ParameterSet::default(),
        &rows(t),
        &mut transcript,
    );
    let opened = committed.and_then(|(commitment, state)| {
        let proof = open_backend_oracle(state, &claim(opening_t).opening(), &mut transcript)?;
        Ok((commitment, proof))
    });
    (opened, transcript)
}

/// A forwarded commit with a backend oracle at t7 (All positions, no siblings) and t12
/// (sampled positions with siblings) returns the CPU commitment, then its
/// opening issues one query inside the oracle's scope and returns the CPU
/// proof with the same transcript; the banks are released when that scope
/// ends.
// keep: (d) backend oracle uses the host proof format
#[test]
fn a_backend_oracle_commit_opens_to_the_host_proof() {
    let mut fingerprints = Vec::<[u8; 32]>::new();
    for (t, all) in [(7, true), (12, false)] {
        let mut backend = Forward(BackendOracle::default());
        let (result, transcript) = backend_oracle_open(&mut backend, t, t);
        let (commitment, proof) = result.unwrap();
        {
            let mut bytes = Vec::new();
            proof.write_for(&mut bytes, TraceOpening::Public);
            fingerprints.push(Sha3_256::digest(bytes).into());
        }
        let mut host = Recorded::new(b"resident");
        let (host_commitment, host_proof) = host_opening(plan(t), &mut host);
        assert_eq!(commitment, host_commitment, "t{t}");
        assert_eq!(proof, host_proof, "t{t}");
        assert_eq!(transcript.events(), host.events(), "t{t}");
        let log = backend.0.log.lock().unwrap();
        let [(queries, siblings)] = log.requests[..] else {
            panic!("t{t}: one query per opening")
        };
        assert_eq!(queries, proof.levels[0].leaves.len(), "t{t}");
        assert_eq!(siblings, proof.levels[0].digests.len(), "t{t}");
        assert_eq!(siblings == 0, all, "t{t}");
        assert_eq!(log.closed, [(true, true)], "t{t}");
        assert!(backend.0.banks.upgrade().is_none(), "t{t}");
        assert!(backend.0.definition.binding.is_none(), "t{t}");
    }
    // Epoch 5 exhaustive and sampled public oracle openings, in that order.
    assert_eq!(
        fingerprints,
        [
            [
                235, 111, 25, 223, 222, 64, 169, 179, 246, 174, 8, 59, 95, 82, 95, 79, 139, 28, 12,
                24, 205, 168, 217, 128, 18, 5, 232, 167, 252, 203, 12, 90
            ],
            [
                211, 224, 73, 34, 83, 139, 90, 226, 128, 21, 183, 186, 204, 10, 254, 14, 65, 66,
                142, 72, 214, 107, 78, 28, 77, 173, 155, 255, 144, 225, 2, 71
            ]
        ]
    );
}

/// Commits and opens on a retained oracle under `plan`, as [`host_opening`].
#[cfg(feature = "test-utils")]
fn oracle_opening<T: PreparedTranscript>(
    backend: &mut BackendOracle,
    plan: CommitPlan,
    transcript: &mut T,
) -> (WhirCommitment, WhirOpeningProof) {
    let t = plan.geometry().log_rows;
    let input = OwnedCommitInput::new(plan, &rows(t)).unwrap();
    let (commitment, state) = commit_backend_oracle_with_input(backend, input, transcript).unwrap();
    let proof = open_backend_oracle(state, &claim(t).opening(), transcript).unwrap();
    (commitment, proof)
}

/// On a native transcript a retained oracle that answers grinds is offered
/// exactly the sites that carry a nonce, and one that opts out is offered none,
/// so the host runs their candidates. Both return the host proof and leave the
/// transcript in the host state. A recorded transcript grinds every site itself.
// keep: (b) opted-out backend oracle leaves native grinds on the host
#[cfg(feature = "test-utils")]
#[test]
fn backend_oracle_grinds_open_to_the_host_proof_with_and_without_search() {
    let geometry = BitsGeometry { log_rows: 7 };
    let oracle = |search| BackendOracle {
        search,
        ..BackendOracle::default()
    };
    for (queries, bits) in [(Queries::All, 4), (Queries::Count(3), 6)] {
        let schedule =
            Schedule::from_levels(geometry, &[(5, 3, 4, queries, GrindBits::new(bits))]).unwrap();
        let plan = CommitPlan::with_schedule(geometry, schedule).unwrap();
        let mut backing = Recorded::new(b"resident");
        let host = backing.integer_prover_transcript();
        let expected = host_opening(plan.clone(), host);
        let (_, proof) = &expected;
        let level = &proof.levels[0];
        let position_nonce = level.nonce.unwrap();
        let nonces = [proof.bridge_nonce, level.nonce, level.batch_nonce]
            .into_iter()
            .chain(level.round_nonces.iter().copied())
            .chain(proof.closing_nonces.iter().copied())
            .flatten()
            .count();

        for search in [true, false] {
            let case = format!("{bits} bits, search {search}");
            let mut backend = oracle(search);
            // The trace rejects a transcript created outside it.
            let ((opened, lanes), work) = trace_permutations(|| {
                let mut backing = Recorded::new(b"resident");
                let transcript = backing.integer_prover_transcript();
                let opened = oracle_opening(&mut backend, plan.clone(), transcript);
                (opened, *transcript.prepare_pow().unwrap().lanes())
            })
            .unwrap();
            assert_eq!(opened, expected, "{case}");
            assert_eq!(&lanes, host.prepare_pow().unwrap().lanes(), "{case}");
            let log = backend.log.lock().unwrap();
            assert_eq!(log.closed, [(true, true)], "{case}");
            if search {
                let positions: Vec<_> = log
                    .searches
                    .iter()
                    .filter(|site| site.phase == WhirPhase::Positions)
                    .map(|site| (site.level, u32::from(site.bits.get())))
                    .collect();
                assert_eq!(positions, [(0, bits)], "{case}");
                assert_eq!(log.searches.len(), nonces, "{case}");
            } else {
                assert!(log.searches.is_empty(), "{case}");
                let tried = if cfg!(feature = "arch") {
                    work.candidates
                } else {
                    work.forks
                };
                assert!(tried > u64::from(position_nonce), "{case}: {tried} tried");
            }
        }

        let mut backend = oracle(true);
        let mut recorded = Recorded::new(b"resident");
        let opened = oracle_opening(&mut backend, plan.clone(), &mut recorded);
        let mut host = Recorded::new(b"resident");
        assert_eq!(opened, host_opening(plan, &mut host), "{bits}");
        assert_eq!(recorded.events(), host.events(), "{bits}");
        assert_eq!(recorded.state(), host.state(), "{bits}");
        assert!(backend.log.lock().unwrap().searches.is_empty(), "{bits}");
    }
}

/// A retained oracle keeps only the compact identity its commit binding
/// exposes, and answers a query issued for that identity; an equal-shaped
/// query of another commit of the same plan and rows is refused before the
/// banks are read.
// keep: (e) retained oracle rejects queries for another commitment
#[test]
fn a_retained_oracle_answers_only_its_own_commits_query() {
    let t = 7;
    let plan = plan(t);
    let rows = rows(t);
    let mut backend = BackendOracle::default();
    let input = OwnedCommitInput::new(plan.clone(), &rows).unwrap();
    let own = input.binding().oracle_binding();
    let output = backend
        .with_commit(input, |commands, input| {
            commands.encode_commit_backend_oracle(input.issue().0)
        })
        .unwrap();
    assert!(backend.definition.binding.is_none());
    let foreign = OwnedCommitInput::new(plan, &rows)
        .unwrap()
        .binding()
        .oracle_binding();
    assert!(!foreign.is(&own) && output.oracle_binding.is(&own));
    let positions: Vec<usize> = (0..16).collect();
    let request = LevelZeroQueryRequest::new(own.clone(), &positions).unwrap();
    let shape = request.shape();
    let replies = output.oracle.with_open(|queries| {
        let refused = queries.gather(LevelZeroQueryRequest::new(foreign, &positions)?);
        Ok((refused, queries.gather(request)))
    });
    let (refused, answered) = replies.unwrap();
    assert!(matches!(
        refused,
        Err(PcsExecutionError::Backend(Fault("foreign query")))
    ));
    let (leaves, digests) = answered.unwrap().checked(shape).unwrap();
    assert_eq!((leaves.len(), digests.len()), (16, 0));
    assert_eq!(backend.log.lock().unwrap().requests, [(16, 0), (16, 0)]);
}

/// An opening that fails inside the oracle's scope (a geometry mismatch
/// before any query, a gather fault, a short reply) returns that error from
/// the scope, which ends with the banks released.
// keep: (e) failed oracle opening releases its banks
#[test]
fn a_failed_backend_oracle_opening_releases_the_banks_in_its_scope() {
    for (gather, opening_t, requests) in [
        (Gather::Exact, 8, 0),
        (Gather::Fails, 10, 1),
        (Gather::Short, 10, 1),
    ] {
        let mut backend = Forward(BackendOracle {
            gather,
            ..BackendOracle::default()
        });
        let (result, _) = backend_oracle_open(&mut backend, 10, opening_t);
        let error = result.unwrap_err();
        let expected = match gather {
            Gather::Exact => matches!(
                error,
                PcsExecutionError::Protocol(WhirError::GeometryMismatch { .. })
            ),
            Gather::Fails => matches!(error, PcsExecutionError::Backend(Fault("gather"))),
            _ => matches!(
                error,
                PcsExecutionError::Protocol(WhirError::Shape { part: WhirPart::Leaves, expected, actual })
                    if actual + 1 == expected
            ),
        };
        assert!(expected, "{error}");
        let log = backend.0.log.lock().unwrap();
        assert_eq!(log.requests.len(), requests, "{error}");
        assert_eq!(log.closed, [(false, true)], "{error}");
        assert!(backend.0.banks.upgrade().is_none());
    }
}

/// A backend reply bound to another commit's request fails before the root
/// is absorbed, and its oracle is dropped without an opening scope.
// keep: (e) opening rejects a foreign commitment reply
#[test]
fn a_backend_oracle_reply_for_another_commit_is_refused_before_the_transcript() {
    let mut backend = Forward(BackendOracle {
        gather: Gather::Foreign,
        ..BackendOracle::default()
    });
    let (result, transcript) = backend_oracle_open(&mut backend, 7, 7);
    assert!(matches!(
        result,
        Err(PcsExecutionError::Protocol(
            WhirError::MerkleAuthentication { level: 0 }
        ))
    ));
    assert_eq!(transcript.events(), NO_EVENTS);
    assert!(backend.0.banks.upgrade().is_none());
    assert_eq!(
        backend.0.log.lock().unwrap().closed,
        [] as [(bool, bool); 0]
    );
}
// keep: (b) the committed opener must accept a scalar-only backend with resident rows
#[test]
fn committed_opening_with_scalar_only_backend() {
    let parameters = ParameterSet::trace(1).unwrap();
    let geometry = BitsGeometry { log_rows: 2 };
    let static_geometry = StaticGeometry::new(1, 2).unwrap();
    let mode = TraceOpening::new(Some(static_geometry));
    let rows = rows(geometry.log_rows);
    let mut backend = BackendOracle {
        scalar_rows: Some(Arc::clone(&rows)),
        ..BackendOracle::default()
    };
    let input = CheckedCommitShape::trace(geometry, parameters, mode)
        .unwrap()
        .attach_backend_oracle(rows.len(), Arc::new(()))
        .unwrap();
    let mut transcript = Recorded::new(b"committed-scalar");
    let (commitment, state) =
        commit_backend_oracle_with_input(&mut backend, input, &mut transcript).unwrap();
    let static_rows = Arc::new(vec![[0; 4]; 1 << static_geometry.log_rows()]);
    let (_, statics) = commit_static(
        static_geometry,
        &static_rows,
        &mut Recorded::new(b"committed-scalar-static"),
    )
    .unwrap();
    let trace = Claim::new(&rows, vec![F128::zero(); 2], vec![F128::zero(); 8]);
    let bytecode = Claim::new(&static_rows, vec![F128::zero()], vec![F128::zero(); 8]);
    let opening = trace.opening();
    let static_opening = StaticOpening {
        geometry: static_geometry,
        bytecode: bytecode.face(),
        image: None,
    };
    let proof =
        open_committed_backend_oracle(state, &statics, &opening, &static_opening, &mut transcript)
            .unwrap();

    let mut host = Recorded::new(b"committed-scalar");
    let (host_commitment, host_state) =
        commit_with_parameters(geometry, parameters, mode, &rows, &mut host).unwrap();
    assert_eq!(commitment, host_commitment);
    assert_eq!(
        proof,
        open_committed(host_state, &statics, &opening, &static_opening, &mut host).unwrap()
    );
    assert_eq!(transcript.events(), host.events());
}

/// Commits the rows of `fixture` on a retained oracle for its committed opening.
#[cfg(feature = "test-utils")]
fn commit_fixture(
    backend: &mut BackendOracle,
    fixture: &Fixture,
) -> (WhirCommitment, BackendProverState<Retained>, Recorded) {
    let mut transcript = Recorded::new(b"slice-join");
    let input = OwnedCommitInput::trace(
        fixture.geometry,
        fixture.parameters,
        fixture.committed(),
        &fixture.rows,
    );
    let (commitment, state) =
        commit_backend_oracle_with_input(backend, input.unwrap(), &mut transcript).unwrap();
    (commitment, state, transcript)
}

#[cfg(feature = "test-utils")]
fn open_fixture(
    state: BackendProverState<Retained>,
    fixture: &Fixture,
    selection: Selection,
    transcript: &mut Recorded,
) -> Result<CommittedOpeningProof, PcsExecutionError<Fault>> {
    open_committed_backend_oracle_with_selection(
        state,
        &fixture.statics,
        &fixture.opening(),
        &fixture.static_opening(),
        selection,
        transcript,
    )
}

#[cfg(feature = "test-utils")]
fn assert_backend_oracle_committed_matches_host(fixture: &Fixture, selection: Selection) {
    let mut backend = BackendOracle::default();
    let (commitment, state, mut backend_oracle) = commit_fixture(&mut backend, fixture);
    let proof = open_fixture(state, fixture, selection.clone(), &mut backend_oracle).unwrap();
    let (host_commitment, host_proof, host) = fixture.prove(selection.clone());
    assert_eq!(commitment, host_commitment);
    assert_eq!(proof, host_proof);
    assert_eq!(
        fixture.wire(&proof, &selection),
        fixture.wire(&host_proof, &selection)
    );
    let verifier = fixture
        .verify(&commitment, &proof, Some(selection))
        .unwrap();
    for other in [&host, &verifier] {
        assert_eq!(backend_oracle.events(), other.events());
        assert_eq!(backend_oracle.state(), other.state());
    }
    let log = backend.log.lock().unwrap();
    assert_eq!(log.requests.len(), 1);
    assert_eq!(log.closed, [(true, true)]);
    assert!(backend.banks.upgrade().is_none());
}

// keep: (b) committed device fallback wire parity
#[cfg(feature = "test-utils")]
#[test]
fn backend_oracle_committed_openings_match_host_bytes_in_both_small_formats() {
    for t in [6, 8, 10] {
        let fixture = Fixture::new(t, 3);
        for selection in [fixture.selection(), Selection::TwoRecursions] {
            assert_backend_oracle_committed_matches_host(&fixture, selection);
        }
    }
}

#[cfg(feature = "test-utils")]
mod backend_oracle_committed_openings_match_host_bytes_at_production_join_geometry {
    use super::*;

    macro_rules! entrance {
        ($join:ident, $two:ident, $nonterminal:literal) => {
            // keep: (b) committed device join wire parity
            #[test]
            fn $join() {
                let fixture = production_join_fixture($nonterminal);
                let selection = Selection::new(
                    fixture.geometry,
                    fixture.static_geometry,
                    fixture.parameters,
                )
                .unwrap();
                assert_backend_oracle_committed_matches_host(&fixture, selection);
            }

            // keep: (b) committed device fallback wire parity
            #[test]
            fn $two() {
                let fixture = production_join_fixture($nonterminal);
                assert_backend_oracle_committed_matches_host(&fixture, Selection::TwoRecursions);
            }
        };
    }

    entrance!(nonterminal_join, nonterminal_two_recursions, true);
    entrance!(terminal_join, terminal_two_recursions, false);
}

// keep: (e) failed join entrance releases its banks
#[cfg(feature = "test-utils")]
#[test]
fn a_failed_backend_oracle_join_entrance_query_returns_an_error_and_releases_the_banks() {
    let fixture = Fixture::new(6, 3);
    let selection = fixture.selection();
    let Selection::Join(join) = &selection else {
        panic!("forced join expected")
    };
    assert_eq!(join.trace_count, 1);
    let mut backend = BackendOracle {
        gather: Gather::Fails,
        ..BackendOracle::default()
    };
    let (_, state, mut transcript) = commit_fixture(&mut backend, &fixture);
    let result = open_fixture(state, &fixture, selection, &mut transcript);
    assert!(matches!(
        result,
        Err(PcsExecutionError::Backend(Fault("gather")))
    ));
    let log = backend.log.lock().unwrap();
    assert_eq!(log.requests.len(), 1);
    assert_eq!(log.closed, [(false, true)]);
    assert!(backend.banks.upgrade().is_none());
}

// keep: (e) failed committed selection releases its banks
#[cfg(feature = "test-utils")]
#[test]
fn a_failed_backend_oracle_committed_selection_releases_the_banks_in_its_scope() {
    let fixture = Fixture::new(6, 3);
    let mut backend = BackendOracle::default();
    let (_, state, mut transcript) = commit_fixture(&mut backend, &fixture);
    let before = transcript.state();
    let mut opening = fixture.opening();
    opening.geometry.log_rows = 0;
    let result = open_committed_backend_oracle(
        state,
        &fixture.statics,
        &opening,
        &fixture.static_opening(),
        &mut transcript,
    );
    assert!(matches!(
        result,
        Err(PcsExecutionError::Protocol(WhirError::MissingParameters {
            log_rows: 0,
            parameter_set
        })) if parameter_set == fixture.parameters.id()
    ));
    assert_eq!(transcript.state(), before);
    let log = backend.log.lock().unwrap();
    assert_eq!(log.requests, [] as [(usize, usize); 0]);
    assert_eq!(log.closed, [(false, true)]);
    assert!(backend.banks.upgrade().is_none());
}

#[cfg(feature = "test-utils")]
#[path = "backend_fault_tests.rs"]
mod faults;
