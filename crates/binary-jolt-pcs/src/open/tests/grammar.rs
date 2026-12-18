//! The literal transcript grammar of a trace opening, call by call.

use super::*;
use binary_jolt_transcript::ScriptedLaneInspection;
use binary_jolt_verifier::whir::fold::FoldForm;

// keep: (d) opening transcript matches the literal protocol grammar
#[test]
fn transcript_calls_and_states_match_literal_protocol_grammar() {
    for t in [1, 5, 6, 10, 22] {
        let fixture = Fixture::new(t);
        let mut transcript = fixture.initial.fork();
        let state = WhirBits::verify_commit_with_schedule(
            fixture.geometry,
            fixture.schedule.clone(),
            &fixture.commitment,
            &mut transcript,
        )
        .unwrap();
        assert_eq!(transcript.events(), fixture.committed.events());
        assert_eq!(transcript.events(), fixture.prover_committed.events());
        // Commit: `root_0`, both sample points, then both sample values.
        let samples = fixture.schedule.commit_samples();
        let mut committed = vec![(0, fixture.commitment.root.to_vec())];
        committed.extend((0..samples).map(|_| (1, Vec::new())));
        if samples != 0 {
            committed.push((0, vec![0; 16 * samples]));
        }
        assert_grammar(
            &fixture.committed.events()[fixture.initial.events().len()..],
            &committed,
        );
        transcript = fixture.opening.fork();
        WhirBits::verify_opening_with_schedule(
            fixture.schedule.clone(),
            state,
            &fixture.request(),
            &fixture.proof,
            &mut transcript,
        )
        .unwrap();
        assert_eq!(transcript.events(), fixture.final_transcript.events());
        assert_eq!(transcript.state(), fixture.final_transcript.state());
        let mut expected = Vec::new();
        let site = |expected: &mut Vec<(u8, Vec<u8>)>, bits: Option<GrindBits>| {
            if bits.is_some() {
                expected.extend([(0, vec![0; 8]), (2, vec![0; 8])]);
            }
        };
        site(
            &mut expected,
            fixture.schedule.parameters().bridge_grind_bits,
        );
        expected.push((1, Vec::new()));
        for (index, level) in fixture.schedule.levels().iter().enumerate() {
            let johnson = level.kind == LevelKind::Johnson;
            let affine = level.kind.fold_form() == FoldForm::Affine;
            if index == 0 && affine && samples != 0 {
                // The bridge phase draws `γ_0` when there are commit samples.
                expected.push((1, Vec::new()));
            }
            if index != 0 {
                site(
                    &mut expected,
                    fixture.schedule.levels()[index - 1].next_batch_grind_bits,
                );
                // λ, then γ at a Johnson level.
                let draws = if johnson { 2 } else { 1 };
                expected.extend((0..draws).map(|_| (1, Vec::new())));
            }
            for bits in &level.fold_grind_bits {
                // A Johnson round sends u_0, u_2, e_0, e_1 and draws a, b.
                let (fields, draws) = if affine { (4, 2) } else { (2, 1) };
                expected.push((0, vec![0; 16 * fields]));
                site(&mut expected, *bits);
                expected.extend((0..draws).map(|_| (1, Vec::new())));
            }
            let overflow = if johnson { level.k } else { 0 };
            if index + 1 < fixture.schedule.levels().len() {
                expected.push((0, vec![0; 32]));
                if overflow != 0 {
                    expected.push((0, vec![0; 16 * overflow]));
                }
                let samples = fixture.schedule.samples_after(index);
                expected.extend((0..samples).map(|_| (1, Vec::new())));
                if samples != 0 {
                    expected.push((0, vec![0; 16 * samples]));
                }
            } else {
                expected.extend([(0, vec![0; 16 * (1 << fixture.schedule.res())])]);
                if overflow != 0 {
                    expected.push((0, vec![0; 16 * overflow]));
                }
            }
            site(&mut expected, level.grind_bits);
            if let Queries::Count(count) = level.queries {
                expected.extend((0..count.div_ceil(4)).map(|_| (1, Vec::new())));
            }
        }
        for bits in &fixture.schedule.parameters().closing_grind_bits {
            expected.push((0, vec![0; 32]));
            site(&mut expected, *bits);
            expected.push((1, Vec::new()));
        }
        assert_grammar(
            &fixture.final_transcript.events()[fixture.opening.events().len()..],
            &expected,
        );
    }
}

fn assert_grammar(calls: &[Call], expected: &[(u8, Vec<u8>)]) {
    assert_eq!(calls.len(), expected.len());
    for (call, (kind, bytes)) in calls.iter().zip(expected) {
        match call {
            Call::Challenges(values) => {
                assert_eq!(*kind, 1);
                assert_eq!(values.len(), 1);
            }
            Call::Squeeze(len) => {
                assert_eq!(*kind, 2);
                assert_eq!(*len, bytes.len());
            }
            Call::Absorb(actual) => {
                assert_eq!(*kind, 0);
                if bytes.first().is_some_and(|byte| *byte != 0) {
                    let mut padded = bytes.clone();
                    if padded.len() > 8 {
                        padded.resize(32, 0);
                    }
                    assert_eq!(actual, &padded);
                } else {
                    assert_eq!(actual.len(), bytes.len());
                }
            }
        }
    }
}
