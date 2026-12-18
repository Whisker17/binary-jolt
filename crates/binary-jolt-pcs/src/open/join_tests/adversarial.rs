#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests inspect certified schedules and assert typed rejection of adversarial proofs"
)]
use crate::open::{
    join,
    join_tests::{entrance, Fixture, LABEL},
    test_support::{changed_records, Call, RecordedExt},
};
use binary_jolt_arith::Configuration;
use binary_jolt_verifier::transcript::BinaryJoltTranscript;
use binary_jolt_verifier::whir::{
    error::{WhirError, WhirPhase},
    join::{CommittedOpeningProof, JoinProof},
    join_schedule::Selection,
    merkle::Leaves,
    params::Schedule,
    wire::WhirLevelProof,
};
use jolt_field::{One, F128};
use jolt_transcript::{protocol_tag, session_id, Script, ScriptedTranscript};

#[derive(Default, Clone)]
struct ChangedScript {
    at: usize,
    draws: usize,
    changed: bool,
}
impl Script<F128> for ChangedScript {
    const UNPRICED: bool = false;
    fn draw(&mut self, values: &mut [F128]) {
        if self.draws == self.at {
            assert_eq!(values.len(), 1);
            values[0] += F128::one();
            self.changed = true;
        }
        self.draws += 1;
    }
}
type ChangedChallenge = ScriptedTranscript<BinaryJoltTranscript, F128, ChangedScript>;

// keep: (e) closing identity binds the join challenge
#[test]
fn changing_only_lambda_join_rejects_the_closing_identity() {
    let fixture = Fixture::new(10, 3);
    let (commitment, proof, recorded) = fixture.prove(fixture.selection());
    let CommittedOpeningProof::Joined(joined) = &proof else {
        panic!("join expected")
    };
    let root = recorded
        .events()
        .iter()
        .position(|call| matches!(call,Call::Absorb(bytes) if bytes.as_slice()==joined.h_root))
        .unwrap();
    let Selection::Join(schedule) = fixture.selection() else {
        panic!("join schedule expected")
    };
    let samples = schedule.tail.commit_samples();
    let at = root
        + 1
        + samples
        + usize::from(samples != 0)
        + 2 * usize::from(schedule.gq.is_some())
        + schedule.query_count.div_ceil(4)
        + 2 * usize::from(schedule.gb.is_some());
    let _lambda_join = recorded.element(at);
    let draw_index = recorded.events()[..at]
        .iter()
        .filter(|event| matches!(event, Call::Challenges(_)))
        .count();
    let mut changed = ChangedChallenge::from_native_session(
        &session_id(),
        &protocol_tag(LABEL),
        ChangedScript {
            at: draw_index,
            ..ChangedScript::default()
        },
    );
    let state = fixture.verify_commit(&commitment, &mut changed).unwrap();
    let statics = fixture.static_opening();
    assert_eq!(
        fixture.verify_selected(state, &statics, &proof, fixture.selection(), &mut changed),
        Err(WhirError::ClosingIdentityMismatch)
    );
    assert!(changed.script().changed);
}

// keep: (e) static opening binds inherited image padding
#[test]
fn changing_image_padding_inside_the_inherited_static_subcube_is_bound() {
    let fixture = Fixture::new(10, 3);
    let selection = fixture.selection();
    let Selection::Join(schedule) = &selection else {
        panic!("join expected")
    };
    let source = Schedule::static_opening(fixture.static_geometry).unwrap();
    let offset = source.offset(schedule.static_count).unwrap();
    let c = source.levels()[schedule.static_count - 1].c;
    // The fixture image has no row variables. Its remaining low row coordinate
    // is padding, while the highest remaining coordinate selects the image face.
    assert!(offset >= 1 && offset < source.mu() - 1);
    let image_role = 1usize << (source.mu() - 1 - offset);
    let padded_image_position = image_role | 1;
    assert!(padded_image_position < 1usize << c);
    let joined_position = 2 * padded_image_position + 1;
    let (commitment, state, mut transcript) = fixture.commit();
    let mut inspected = false;
    let proof = join::open_committed_inspected(
        state,
        &fixture.statics,
        &fixture.opening(),
        &fixture.static_opening(),
        selection.clone(),
        &mut transcript,
        &mut |message| {
            message[joined_position] += F128::one();
            inspected = true;
        },
    )
    .unwrap();
    assert!(inspected);
    assert_eq!(
        fixture.verify(&commitment, &proof, Some(selection)).err(),
        Some(WhirError::ClosingIdentityMismatch)
    );
}

fn increment(value: F128) -> F128 {
    value + F128::one()
}

// keep: (e) verification binds every source prefix round and nonce
#[test]
fn every_source_prefix_round_and_nonce_is_bound() {
    let fixture = Fixture::new(18, 14);
    let (commitment, proof, _) = fixture.prove(fixture.selection());
    let CommittedOpeningProof::Joined(original) = proof else {
        panic!("join expected")
    };
    assert_ne!(original.trace.prefix, [] as [WhirLevelProof; 0]);
    assert_eq!(original.statics.prefix, [] as [WhirLevelProof; 0]);
    let reject = |change: &dyn Fn(&mut JoinProof)| {
        let mut changed = original.clone();
        change(&mut changed);
        let changed = CommittedOpeningProof::Joined(changed);
        fixture
            .verify(&commitment, &changed, Some(fixture.selection()))
            .err()
            .unwrap()
    };
    let out_of_range = Some(u32::MAX);
    for (source, honest) in [&original.trace, &original.statics].into_iter().enumerate() {
        for (level, prefix) in honest.prefix.iter().enumerate() {
            for rounds in changed_records(&prefix.rounds, increment) {
                let _ = reject(&|proof| {
                    entrance(proof, source).prefix[level]
                        .rounds
                        .clone_from(&rounds);
                });
            }
            for round in (0..prefix.rounds.len()).filter(|&i| prefix.round_nonces[i].is_some()) {
                let error = reject(&|proof| {
                    entrance(proof, source).prefix[level].round_nonces[round] = out_of_range;
                });
                assert!(matches!(
                    error,
                    WhirError::NonceShape {
                        phase: WhirPhase::Fold,
                        ..
                    }
                ));
            }
            if prefix.batch_nonce.is_some() {
                let error = reject(&|proof| {
                    entrance(proof, source).prefix[level].batch_nonce = out_of_range;
                });
                assert!(matches!(error, WhirError::NonceShape { .. }));
            }
            if prefix.nonce.is_some() {
                let error = reject(&|proof| {
                    entrance(proof, source).prefix[level].nonce = out_of_range;
                });
                assert!(matches!(error, WhirError::NonceShape { .. }));
            }
        }
        if honest.batch_nonce.is_some() {
            let error = reject(&|proof| entrance(proof, source).batch_nonce = out_of_range);
            assert!(matches!(
                error,
                WhirError::NonceShape {
                    phase: WhirPhase::Batch,
                    ..
                }
            ));
        }
        for rounds in changed_records(&honest.rounds, increment) {
            let _ = reject(&|proof| entrance(proof, source).rounds.clone_from(&rounds));
        }
        for round in (0..honest.rounds.len()).filter(|&i| honest.round_nonces[i].is_some()) {
            let error = reject(&|proof| entrance(proof, source).round_nonces[round] = out_of_range);
            assert!(matches!(
                error,
                WhirError::NonceShape {
                    phase: WhirPhase::Fold,
                    ..
                }
            ));
        }
    }
}

// keep: (e) join writer rejects malformed proofs before writing
#[test]
fn malformed_typed_join_writes_no_bytes() {
    let fixture = Fixture::new(10, 3);
    let (_, proof, _) = fixture.prove(fixture.selection());
    let CommittedOpeningProof::Joined(original) = proof else {
        panic!("join expected")
    };
    for part in 0..4 {
        let mut changed = original.clone();
        match part {
            0 => changed.bridge_nonce = None,
            1 => {
                let _ = changed.trace.rounds.pop();
            }
            2 => changed.batch_nonce = None,
            _ => {
                let _ = changed.statics.round_nonces.pop();
            }
        }
        let mut out = vec![0x79];
        assert!(CommittedOpeningProof::Joined(changed)
            .write_with_selection(
                &mut out,
                fixture.context(),
                Configuration::RV64I,
                &fixture.selection()
            )
            .is_err());
        assert_eq!(out, [0x79]);
    }
}

// keep: (e) two-recursion writer rejects oversized authentication data atomically
#[test]
fn two_recursion_writer_rejects_unbounded_leaf_and_digest_shapes_atomically() {
    let fixture = Fixture::new(10, 3);
    let (_, original, _) = fixture.prove(Selection::TwoRecursions);
    for part in 0..3 {
        let mut changed = original.clone();
        let CommittedOpeningProof::TwoRecursions { trace, statics } = &mut changed else {
            panic!("two recursions expected")
        };
        if part == 0 {
            let width = trace.levels[0].leaves.width();
            trace.levels[0].leaves = Leaves::new(Vec::new(), width).unwrap();
        } else if part == 1 {
            let level = Schedule::public_trace(fixture.geometry, fixture.context().parameters)
                .unwrap()
                .levels()[0]
                .clone();
            let positions = 1usize << level.d;
            let width = trace.levels[0].leaves.width();
            trace.levels[0].leaves = Leaves::new(vec![0; (positions + 1) * width], width).unwrap();
        } else {
            statics.levels[0].digests.push([0; 4]);
        }
        let mut out = vec![0x79];
        assert!(changed
            .write_with_selection(
                &mut out,
                fixture.context(),
                Configuration::RV64I,
                &Selection::TwoRecursions
            )
            .is_err());
        assert_eq!(out, [0x79]);
    }
}
