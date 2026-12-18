#![expect(clippy::unwrap_used, reason = "tests")]

use binary_jolt_keccak_gkr::{Challenger, OutputClaim, Shape, GKR_DOMAIN};
use binary_jolt_transcript::LaneKeccak;
use jolt_field::{Zero, F128};
use jolt_transcript::prover_transcript;

use super::{Adapter, Error, PermutationStatement, WRAPPER_LABEL};
use crate::{event_schedule, nonce::ReplayNonces, Action, EventSchedule, Phase};

// keep: (b) independent admissions reuse the same immutable native schedule
#[test]
fn native_schedule_is_shared_by_shape() {
    let shape = Shape::new(9, 12).unwrap();
    let first = EventSchedule::shared(shape, 0).unwrap();
    let second = EventSchedule::shared(shape, 0).unwrap();
    assert!(std::ptr::eq(first, second));
    let wrong_depth = Shape::new(9, 1).unwrap();
    assert_eq!(
        EventSchedule::shared(wrong_depth, 0).err(),
        Some(Error::Shape)
    );
}

// keep: (a) One depth-12 reduction is bound at exactly its full instance point.
#[test]
fn wrapper_requires_the_full_instance_point_and_depth_twelve() {
    let output = OutputClaim {
        instance: vec![F128::zero(); 20],
        lanes: [F128::zero(); 25],
    };
    let shape = Shape::new(20, 12).unwrap();
    assert!(PermutationStatement::new(shape, output.clone()).is_ok());
    for (bits, depth) in [(19, 12), (21, 12), (20, 24)] {
        assert!(matches!(
            PermutationStatement::new(Shape::new(bits, depth).unwrap(), output.clone()),
            Err(Error::Shape)
        ));
    }
}

#[test]
fn schedule_matches_spec_site_inventory_and_native_proof_lengths() {
    for (k, fields, sites, trials, cubic_rounds) in [
        (9, 1238, 246, 1664, 204),
        (14, 1358, 306, 1904, 264),
        (18, 1454, 354, 2096, 312),
    ] {
        let shape = Shape::new(k, 12).unwrap();
        let schedule = event_schedule(shape).unwrap();
        for event in &schedule {
            match event.action {
                Action::Sample { bits, .. } if bits > 0 => {
                    let row = event.challenge_row().unwrap();
                    assert_eq!(row.bits, bits);
                    assert!(row.degree <= 1 << bits);
                }
                _ => assert!(event.challenge_row().is_none()),
            }
        }
        let difficulties: Vec<_> = schedule
            .iter()
            .filter_map(|event| match event.action {
                Action::Sample { bits, .. } if bits > 0 => Some(bits),
                _ => None,
            })
            .collect();
        assert_eq!(difficulties.len(), sites);
        assert_eq!(
            difficulties
                .iter()
                .map(|bits| 1usize << bits)
                .sum::<usize>(),
            trials
        );
        for (bits, count) in [(6, 12), (4, 1), (3, 1), (2, cubic_rounds), (1, 28)] {
            assert_eq!(
                difficulties
                    .iter()
                    .filter(|&&actual| actual == bits)
                    .count(),
                count
            );
        }
        assert_eq!(
            schedule
                .iter()
                .filter(|event| matches!(event.action, Action::Observe { .. })
                    && !matches!(event.phase, Phase::NativeShape | Phase::OutputLanes))
                .count(),
            fields
        );
        assert_eq!(shape.proof_len(), fields);
        for event in &schedule {
            if let Action::Sample { coordinate, bits } = event.action {
                let expected = match event.phase {
                    Phase::InitialVector => Some(if coordinate == 0 { 4 } else { 0 }),
                    Phase::SliceVector => Some(if coordinate == 0 { 3 } else { 0 }),
                    Phase::Product { .. } => Some(6),
                    Phase::PackSegment { .. } | Phase::Position { .. } => Some(2),
                    Phase::Beta { .. }
                    | Phase::MiddleRound { .. }
                    | Phase::InputPack { .. }
                    | Phase::InputSlot { .. } => Some(1),
                    _ => None,
                };
                assert_eq!(Some(bits), expected, "{event:?}");
            }
        }
        for phase in [Phase::InitialVector, Phase::SliceVector] {
            let vector: Vec<_> = schedule
                .iter()
                .filter(|event| event.phase == phase)
                .collect();
            assert_eq!(vector.len(), 6);
            assert!(matches!(
                vector[0].action,
                Action::Sample {
                    bits: 3 | 4,
                    coordinate: 0
                }
            ));
            assert!(vector[1..]
                .iter()
                .all(|event| matches!(event.action, Action::Sample { bits: 0, .. })));
        }
    }
    assert_eq!(
        event_schedule(Shape::new(9, 24).unwrap()),
        Err(Error::Shape)
    );
}

#[test]
fn challenger_rejects_wrong_phase_binding_and_missing_events() {
    let shape = Shape::new(9, 12).unwrap();
    let statement = PermutationStatement::new(
        shape,
        OutputClaim {
            instance: vec![F128::zero(); 9],
            lanes: [F128::zero(); 25],
        },
    )
    .unwrap();
    let mut native = prover_transcript::<LaneKeccak>(&[0; 32], &[0u64; 4]);
    let mut adapter = Adapter::new(&mut native, &statement, ReplayNonces::new(&[])).unwrap();
    assert_eq!(adapter.sample(), F128::zero());
    assert!(matches!(
        adapter.finish(),
        Err(Error::Schedule { at: 0, .. })
    ));

    let mut adapter = Adapter::new(&mut native, &statement, ReplayNonces::new(&[])).unwrap();
    adapter.observe_label(GKR_DOMAIN);
    assert_eq!(adapter.redraw(), F128::zero());
    assert_eq!(adapter.finish(), Err(Error::Transcript));

    let mut adapter = Adapter::new(&mut native, &statement, ReplayNonces::new(&[])).unwrap();
    adapter.observe_label(b"wrong-phase");
    assert_eq!(
        adapter.finish(),
        Err(Error::Binding {
            phase: Phase::NativeLabel
        })
    );

    let mut adapter = Adapter::new(&mut native, &statement, ReplayNonces::new(&[])).unwrap();
    adapter.observe_label(GKR_DOMAIN);
    adapter.observe(F128::from_raw(9));
    adapter.observe(F128::from_raw(12));
    for _ in 0..24 {
        adapter.observe(F128::zero());
    }
    let _ = adapter.sample();
    assert!(
        matches!(adapter.finish(), Err(Error::Schedule { expected: Some(event), .. })
        if event.phase == Phase::OutputLanes && event.action == Action::Observe { message: 24 })
    );

    let mut adapter = Adapter::new(&mut native, &statement, ReplayNonces::new(&[])).unwrap();
    adapter.observe_label(GKR_DOMAIN);
    adapter.observe(F128::from_raw(18));
    assert_eq!(
        adapter.finish(),
        Err(Error::Binding {
            phase: Phase::NativeShape
        })
    );

    let mut adapter = Adapter::new(&mut native, &statement, ReplayNonces::new(&[])).unwrap();
    adapter.at = adapter.events.len();
    adapter.observe(F128::zero());
    assert!(matches!(
        adapter.finish(),
        Err(Error::Schedule { expected: None, .. })
    ));
}

// keep: (d) both native Keccak transcript labels are pinned
#[test]
fn keccak_labels_are_binary_jolt_names() {
    assert_eq!(GKR_DOMAIN, b"binary-jolt-keccak-gkr-v1");
    assert_eq!(WRAPPER_LABEL, b"binary-jolt-keccak-wrapper-v1");
}

// keep: (a) the shape-only wrapper builder admits exactly the native depth.
#[cfg(feature = "prover")]
#[test]
fn native_schedule_admission() {
    for log in Shape::MIN_LOG_INSTANCES..=Shape::MAX_LOG_INSTANCES {
        for depth in 1..=24 {
            let Ok(shape) = Shape::new(log, depth) else {
                continue;
            };
            match super::gkr_schedule(shape) {
                Ok(_) => assert_eq!(depth, 12),
                Err(error) => {
                    assert_ne!(depth, 12);
                    assert_eq!(error, Error::Shape);
                }
            }
        }
    }
}
