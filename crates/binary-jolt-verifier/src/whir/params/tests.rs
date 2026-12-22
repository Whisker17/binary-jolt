use super::{
    CommitmentDescriptor, LevelKind, LevelParameters, ParameterSet, Queries, Schedule, SetRole,
    DEFAULT_SET_ID, MAX_DOMAIN_VARIABLES,
};
use crate::commitment::{BitsGeometry, StaticGeometry};
use crate::error::KeyError;
use crate::grinding::GrindBits;
use crate::whir::code::DomainTable;
use crate::whir::error::{WhirError, WhirPart};
use binary_jolt_arith::Configuration;
use jolt_field::F128;

// keep: (e) WHIR domain construction rejects dimensions above the cap
#[test]
fn domain_cap_is_the_domain_table_bound() {
    assert!(DomainTable::<F128>::check_dimensions(0, MAX_DOMAIN_VARIABLES).is_ok());
    assert!(DomainTable::<F128>::check_dimensions(0, MAX_DOMAIN_VARIABLES + 1).is_err());
}

/// Ids 1..=6 are the trace sets and 7..=10 the BitZ auxiliary sets r5-s1 to
/// r8-s1. A native statement may configure only a trace set.
// keep: (e) Native configuration rejects auxiliary parameter sets
#[test]
fn only_trace_sets_are_configurable() {
    // keep: (d) the exported default WHIR ID names the default parameter record
    assert_eq!(ParameterSet::default().id(), DEFAULT_SET_ID);

    for id in 0..=u8::MAX {
        let role = ParameterSet::new(id).ok().map(ParameterSet::role);
        let expected = match id {
            1..=6 => Some(SetRole::Trace),
            7..=10 => Some(SetRole::Auxiliary),
            _ => None,
        };
        assert_eq!(role, expected, "set {id}");
        assert_eq!(
            ParameterSet::trace(id).ok(),
            ParameterSet::new(id)
                .ok()
                .filter(|_| role == Some(SetRole::Trace)),
            "set {id}"
        );
    }
    for (id, rate) in (7..=10).zip(5..=8) {
        let set = ParameterSet::new(id).unwrap();
        assert_eq!(
            (set.name(), set.log_inverse_rate(), set.shrink()),
            (format!("r{rate}-s1").as_str(), rate, 1)
        );
        assert_eq!(
            ParameterSet::trace(id),
            Err(WhirError::UnsupportedParameterSet { id })
        );
    }
}

fn exact_rows(
    levels: &[LevelParameters],
) -> impl ExactSizeIterator<Item = (LevelKind, &LevelParameters)> {
    levels.iter().map(|level| (LevelKind::Exact, level))
}

/// Every configuration's static geometry is that of `rv64i`, so it opens on
/// the same Johnson static row.
// keep: (d) Configured static openings match the Johnson commitment geometry
#[test]
fn every_configuration_opens_on_the_johnson_static_rows() {
    for configuration in (0..64).map(|mask| Configuration::from_mask(mask).unwrap()) {
        for b in 1..=28 {
            for m in 2..=26 {
                assert_eq!(
                    StaticGeometry::configured(configuration, b, m),
                    StaticGeometry::new(b, m),
                    "{configuration} b={b} m={m}"
                );
            }
        }
        assert_eq!(
            StaticGeometry::configured(configuration, 29, 2),
            Err(KeyError::BytecodeDimension)
        );
        for b_s in 2..=29 {
            let geometry = StaticGeometry::configured(configuration, b_s - 1, 2).unwrap();
            assert_eq!(geometry.log_rows(), b_s);
            assert_eq!(
                Schedule::static_opening(geometry).unwrap(),
                Schedule::static_johnson(b_s).unwrap()
            );
        }
    }
}

// keep: (e) Malformed parameter records fail before schedule construction
#[test]
fn malformed_records_fail_before_construction() {
    const GOOD: LevelParameters = LevelParameters {
        k: 1,
        c: 2,
        d: 3,
        queries: Queries::All,
        grind_bits: None,
        fold_bits: &[1],
        next_batch_bits: 0,
    };
    let good = GOOD;
    for bad in [
        LevelParameters { c: 3, ..good },
        LevelParameters { d: 2, ..good },
        LevelParameters {
            queries: Queries::Count(0),
            ..good
        },
        LevelParameters {
            grind_bits: GrindBits::new(1),
            ..good
        },
        LevelParameters {
            fold_bits: &[],
            ..good
        },
        LevelParameters {
            next_batch_bits: 1,
            ..good
        },
    ] {
        let levels = [bad];
        // Local malformed levels use the same validation as generated records.
        assert_eq!(
            Schedule::validate_records(3, exact_rows(&levels), &[1, 1]),
            Err(WhirError::InvalidSchedule { level: 0 })
        );
    }
    let levels = [
        LevelParameters {
            k: 1,
            c: 4,
            d: 6,
            next_batch_bits: 6,
            ..GOOD
        },
        LevelParameters {
            k: 2,
            c: 2,
            d: 6,
            fold_bits: &[1, 1],
            ..GOOD
        },
    ];
    assert_eq!(
        Schedule::validate_records(5, exact_rows(&levels), &[1, 1]),
        Err(WhirError::InvalidSchedule { level: 1 })
    );
    for log_rows in [0, 33, usize::MAX] {
        assert_eq!(
            Schedule::new(BitsGeometry { log_rows }),
            Err(WhirError::UnsupportedGeometry { log_rows })
        );
    }
    for id in [0, u8::MAX] {
        assert_eq!(
            ParameterSet::new(id),
            Err(WhirError::UnsupportedParameterSet { id })
        );
    }
}

// keep: (e) Lane widths reject unrepresentable exponents
#[test]
fn lane_count_rejects_unrepresentable_exponents() {
    let schedule = Schedule::new(BitsGeometry { log_rows: 1 }).unwrap();
    for k in [usize::BITS as usize, usize::MAX] {
        let mut level = schedule.levels()[0].clone();
        level.k = k;
        assert_eq!(
            level.lanes(),
            Err(WhirError::LengthOverflow {
                part: WhirPart::Leaves
            })
        );
    }
}

// keep: (e) Explicit schedules reject inconsistent opening chains
#[cfg(feature = "test-utils")]
#[test]
fn explicit_schedule_checks_chain_without_claiming_soundness() {
    let geometry = BitsGeometry { log_rows: 11 };
    let levels = [(5, 7, 8, Queries::All, None), (3, 4, 7, Queries::All, None)];
    let schedule = Schedule::from_levels(geometry, &levels).unwrap();
    assert_eq!(schedule.mu(), 12);
    assert_eq!(schedule.res(), 4);
    assert_eq!(schedule.offset(1), Some(5));
    assert_eq!(schedule.levels()[1].lanes().unwrap(), 8);
    assert_eq!(schedule.levels()[1].leaf_bytes, 128);
    assert_eq!(
        Schedule::from_levels(geometry, &[]),
        Err(WhirError::Shape {
            part: WhirPart::Levels,
            expected: 1,
            actual: 0,
        })
    );
    for (bad_levels, expected, actual) in [
        (
            [(4, 7, 8, Queries::All, None), (3, 4, 7, Queries::All, None)],
            12,
            11,
        ),
        (
            [(5, 7, 8, Queries::All, None), (2, 4, 7, Queries::All, None)],
            7,
            6,
        ),
    ] {
        assert_eq!(
            Schedule::from_levels(geometry, &bad_levels),
            Err(WhirError::Shape {
                part: WhirPart::Rounds,
                expected,
                actual,
            })
        );
    }
    let nonproduction = Schedule::from_levels(
        geometry,
        &[
            (5, 7, 7, Queries::Count(0), GrindBits::new(4)),
            (3, 4, 4, Queries::All, None),
        ],
    )
    .unwrap();
    assert_eq!(nonproduction.levels()[0].d, 7);
    assert_eq!(nonproduction.levels()[0].queries, Queries::Count(0));
    assert_eq!(nonproduction.levels()[0].grind_bits, GrindBits::new(4));
    assert_eq!(
        Schedule::from_levels(
            BitsGeometry {
                log_rows: usize::MAX
            },
            &[(0, 0, 0, Queries::All, None)]
        ),
        Err(WhirError::LengthOverflow {
            part: WhirPart::Rounds
        })
    );
}

// keep: (e) Source compatibility checks each commitment field
#[test]
fn source_compatibility_checks_each_commitment_field() {
    let geometry = BitsGeometry { log_rows: 20 };
    let configured = Schedule::public_trace(geometry, ParameterSet::new(1).unwrap()).unwrap();
    let configured = CommitmentDescriptor::try_from(&configured).unwrap();
    assert_eq!(
        configured,
        CommitmentDescriptor {
            mu: 21,
            kind: LevelKind::Johnson,
            k: 5,
            c: 16,
            d: 17,
            commit_samples: 2,
        }
    );
    let source = Schedule::public_trace(geometry, ParameterSet::new(5).unwrap()).unwrap();
    assert!(CommitmentDescriptor::try_from(&source)
        .unwrap()
        .compatible_with(&configured));
    for changed in [
        CommitmentDescriptor {
            mu: 22,
            ..configured
        },
        CommitmentDescriptor {
            kind: LevelKind::Exact,
            ..configured
        },
        CommitmentDescriptor { k: 4, ..configured },
        CommitmentDescriptor {
            c: 15,
            ..configured
        },
        CommitmentDescriptor {
            d: 18,
            ..configured
        },
        CommitmentDescriptor {
            commit_samples: 1,
            ..configured
        },
    ] {
        assert!(!changed.compatible_with(&configured), "{changed:?}");
    }
}
