//! Openings under each certified parameter set and its wire prefix.

use super::*;
use binary_jolt_verifier::hash_suite::HashSuite;
use binary_jolt_verifier::whir::params::TraceOpening;

fn committed_trace_round_trip(log_rows: usize) {
    let geometry = BitsGeometry { log_rows };
    let schedule = Schedule::public_trace(geometry, Default::default()).unwrap();
    let fixture = Fixture::build(geometry.log_rows, Some(schedule), |_, _| {});
    fixture.accepted();
    let (commitment, proof) = fixture.wire();
    assert_eq!(
        WhirCommitment::read_with_schedule(&commitment, &fixture.schedule),
        Some(fixture.commitment.clone())
    );
    assert_eq!(
        WhirOpeningProof::read_with_schedule(&proof, &fixture.schedule).unwrap(),
        fixture.proof
    );
}

// keep: (b) large committed trace geometry admission
#[test]
fn committed_trace_large_cpu_geometry_round_trips() {
    committed_trace_round_trip(22);
}

// keep: (b) large committed trace geometry admission
#[test]
#[ignore = "requires 32 GiB free memory; select this test with nextest --run-ignored only"]
fn committed_trace_at_log_rows_twenty_seven_round_trips() {
    committed_trace_round_trip(27);
}

// keep: (e) opening rejects a mismatched parameter ID before challenges
#[test]
fn opening_parameter_id_only_mismatch_rejects_before_challenges() {
    let fixture = Fixture::new(6);
    let mut transcript = fixture.initial.fork();
    let state = WhirBits::verify_commit(
        &(),
        HashSuite::Sha3_256,
        fixture.geometry,
        TraceOpening::Public,
        &fixture.commitment,
        &mut transcript,
    )
    .unwrap();
    let mut proof = fixture.proof.clone();
    proof.parameters = ParameterSet::new(2).unwrap();
    let calls = transcript.events().len();
    assert_eq!(
        WhirBits::verify_opening(&(), state, &fixture.request(), &proof, &mut transcript),
        Err(WhirError::ParameterSetMismatch {
            expected: fixture.commitment.parameters.id(),
            actual: 2
        }),
    );
    assert_eq!(transcript.events().len(), calls);
}

// keep: (d) parameter ID wire prefix and transcript order
#[test]
fn parameter_wire_prefix_and_precommit_transcript_order() {
    let geometry = BitsGeometry { log_rows: 6 };
    let rows: Arc<[[u64; 4]]> = vec![[0; 4]; 64].into();
    let mut prover = Recorded::new(b"parameter_prefix");
    let parameters = ParameterSet::new(2).unwrap();
    let (commitment, _) = commit_with_parameters(
        geometry,
        parameters,
        TraceOpening::Public,
        &rows,
        &mut prover,
    )
    .unwrap();
    let mut encoded = Vec::new();
    commitment.write(&mut encoded);
    assert_eq!(encoded.get(..2), Some([0xff, 2].as_slice()));
    assert_eq!(
        prover.events(),
        vec![Call::Absorb(commitment.root.to_vec())]
    );
    let mut verifier = Recorded::new(b"parameter_prefix");
    let _ = WhirBits::verify_commit(
        &(),
        HashSuite::Sha3_256,
        geometry,
        TraceOpening::Public,
        &commitment,
        &mut verifier,
    )
    .unwrap();
    assert_eq!(prover.events(), verifier.events());
    encoded[1] = 0;
    assert!(WhirCommitment::read(&encoded, geometry).is_none());
    encoded[1] = 1;
    assert!(WhirCommitment::read(&encoded, geometry).is_none());
    let mut unprefixed = commitment;
    unprefixed.parameters = ParameterSet::new(1).unwrap();
    unprefixed.root[0] = 0xff;
    encoded.clear();
    unprefixed.write(&mut encoded);
    assert_eq!(WhirCommitment::read(&encoded, geometry), Some(unprefixed));
}
/// Commits `2^log_rows` random rows under `parameters` with `suite`, opens them
/// at a random point and checks that the verifier accepts the honest opening
/// and its wire round trip, and rejects a changed closing round, a flipped
/// level-0 leaf and verification under the other suite.
fn open_and_verify(log_rows: usize, parameters: ParameterSet, seed: u64, suite: HashSuite) {
    let geometry = BitsGeometry { log_rows };
    let rows = Words(seed).rows(log_rows);
    let initial = Recorded::new(b"all_parameter_sets");
    let mut prover = initial.fork();
    let plan = CommitPlan::trace(geometry, parameters, TraceOpening::Public).unwrap();
    let (commitment, state) =
        crate::commit::commit_with_plan(plan.with_hash_suite(suite), &rows, &mut prover).unwrap();
    let expected_samples = Schedule::public_trace(geometry, parameters)
        .unwrap()
        .commit_samples();
    assert_eq!(commitment.samples.len(), expected_samples);
    let row_point = draws(&mut prover, log_rows);
    let claim = Claim::new(&rows, row_point, draws(&mut prover, 8));
    let opening = claim.opening();
    let proof = open(state, &opening, &mut prover).unwrap();
    let verify_in = |suite, proof: &WhirOpeningProof| {
        let mut verifier = initial.fork();
        let state = WhirBits::verify_commit(
            &(),
            suite,
            geometry,
            TraceOpening::Public,
            &commitment,
            &mut verifier,
        )
        .unwrap();
        let _ = draws(&mut verifier, log_rows + 8);
        WhirBits::verify_opening(&(), state, &opening, proof, &mut verifier).map(|()| verifier)
    };
    let verify = |proof: &WhirOpeningProof| verify_in(suite, proof);
    let label = format!("{} at {log_rows} under {suite:?}", parameters.name());
    let verifier = verify(&proof).unwrap();
    assert_eq!(prover.events(), verifier.events(), "{label}");
    for other in HashSuite::ALL.into_iter().filter(|&other| other != suite) {
        assert_eq!(
            verify_in(other, &proof).err(),
            Some(WhirError::MerkleAuthentication { level: 0 }),
            "{label}"
        );
    }
    let mut tampered = proof.clone();
    tampered.closing_rounds[0][0] = changed(tampered.closing_rounds[0][0]);
    assert!(verify(&tampered).is_err(), "{label}");
    let mut tampered = proof.clone();
    tampered.levels[0].leaves = flip_first_lane(&tampered.levels[0].leaves);
    assert_eq!(
        verify(&tampered).err(),
        Some(WhirError::MerkleAuthentication { level: 0 }),
        "{label}"
    );
    let mut bytes = Vec::new();
    commitment.write(&mut bytes);
    assert_eq!(WhirCommitment::read(&bytes, geometry), Some(commitment));
    bytes.clear();
    proof.write(&mut bytes);
    assert_eq!(
        WhirOpeningProof::read_with_parameters(&bytes, geometry, parameters),
        Some(proof)
    );
}

// keep: (e) registered schedules and both hash suites reject tampered openings
#[test]
fn honest_openings_every_registered_parameter_set() {
    for id in 1..=10 {
        let parameters = ParameterSet::new(id).unwrap();
        open_and_verify(6, parameters, 0x712b_203c_917a_6103, HashSuite::Sha3_256);
    }
    let parameters = ParameterSet::default();
    open_and_verify(8, parameters, 0x5be0_cd19_137e_2179, HashSuite::Keccak256);
}

/// The auxiliary sets r5-s1 to r8-s1 at `t = 12`, the BitZ auxiliary root of
/// capacity 2^20 bits, where level 0 is a Johnson level with commit samples.
// keep: (e) auxiliary Johnson schedules reject tampered openings
#[test]
fn auxiliary_sets_open_a_johnson_level_zero() {
    for id in 7..=10 {
        let parameters = ParameterSet::new(id).unwrap();
        let schedule = Schedule::public_trace(BitsGeometry { log_rows: 12 }, parameters);
        assert_eq!(schedule.unwrap().levels()[0].kind, LevelKind::Johnson);
        let seed = 0x3c91_7a61_0371_2b20 + u64::from(id);
        open_and_verify(12, parameters, seed, HashSuite::Sha3_256);
    }
}
