use super::*;
use crate::bitz::piop::{INNER_DEGREE, OUTER_DEGREE};
use serde_json::json;

// keep: (d) Compare the joint schedule with the independent reference planner.
#[test]
fn joint_m_and_xbigint_plan_matches_section_14() {
    let reference: Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/bitz_mixed_big.json")).unwrap();
    let check = |name: &str, actual: Value| assert_eq!(actual, reference[name], "{name}");
    let count = |class: IntegerClass| {
        reference["counts"][CLASS_NAMES[class as usize]]
            .as_u64()
            .unwrap_or(0)
    };
    let m = MOpcode::ALL.map(|op| count(IntegerClass::of_opcode(op)));
    let bigint = IntegerClass::BIGINT.map(count);
    let joint = plan_bigint_records(&m, &bigint, int(&reference["log_t"]) as u8)
        .unwrap()
        .unwrap();
    let schedule = &joint.schedule;
    check("log_n", json!(joint.layout.log_N));
    check("defect", json!(joint.defect_bits));
    assert_eq!(
        joint.fq_multiplications, 6_363,
        "front-end Fq multiplications (Python model: {})",
        reference["fq_multiplications"]
    );
    assert_eq!(
        schedule.work, 125_374,
        "verifier work (Python model: {})",
        reference["work"]
    );
    let levels = schedule.levels.as_slice();
    assert_eq!(
        levels
            .iter()
            .map(|l| (l.n(), l.r(), l.columns()))
            .collect::<Vec<_>>(),
        [
            (27, 11, 65_536),
            (23, 11, 4_096),
            (19, 11, 256),
            (15, 12, 8)
        ],
        "(n, r, C) by level (Python model: {})",
        reference["levels"]
    );
    let PrimeSource::Sampled {
        r_max,
        eighths,
        low,
        high,
        projection_grind,
    } = schedule.prime
    else {
        panic!("the joint M + Xbigint plan must sample q");
    };
    check("r_max", json!(r_max));
    check(
        "prime",
        json!({
            "branch": "sampled", "eighths": eighths, "low": low.to_string(),
            "high": high.to_string(), "projection_bits": projection_grind,
        }),
    );
    let largest_q = high - 1;
    assert_prime_bounds(schedule, largest_q);

    let aux = schedule.aux.unwrap();
    let aux_layout = schedule.levels.aux_layout();
    assert_eq!(
        aux_layout
            .tables()
            .iter()
            .map(|t| (t.offset(), t.log_bits()))
            .collect::<Vec<_>>(),
        [(0, 23), (8_388_608, 19), (8_912_896, 15)],
        "auxiliary tables (Python model: {})",
        reference["aux"]["tables"]
    );
    assert_eq!(
        aux_layout.capacity_log(),
        Some(24),
        "auxiliary capacity (Python model log capacity: {})",
        reference["aux"]["capacity_log"]
    );
    assert_eq!(
        aux.live_bits, 8_945_664,
        "live auxiliary bits (Python model: {})",
        reference["aux"]["live_bits"]
    );
    assert_eq!(
        json!(aux.rate_log),
        reference["aux"]["rate_log"],
        "auxiliary rate"
    );

    let late = joint.late.unwrap();
    let Placement::JointLate {
        comparison: Some(comparison),
        decoder,
    } = late
    else {
        panic!("the workload has comparisons and a packed-REM decoder");
    };
    check(
        "late",
        json!({
            "placement": "joint_late", "rounds": late.rounds(), "elements": late.elements(),
            "comparison": [comparison.log_records, comparison.bit_rounds],
            "decoder": [decoder.log_records, decoder.bit_rounds],
        }),
    );
    let sites = schedule.sites;
    let low_grind = schedule.prime.fq_grind(sites, low).unwrap();
    let high_grind = schedule.prime.fq_grind(sites, largest_q).unwrap();
    for (name, coefficient, count, low_bits, high_bits) in [
        ("joint", sites.joint, 1, low_grind.joint, high_grind.joint),
        (
            "outer",
            OUTER_DEGREE as u64,
            sites.outer_rounds,
            low_grind.outer,
            high_grind.outer,
        ),
        ("lambda", 1, 1, low_grind.lambda, high_grind.lambda),
        (
            "inner",
            INNER_DEGREE as u64,
            sites.inner_rounds,
            low_grind.inner,
            high_grind.inner,
        ),
    ] {
        assert_eq!(
            json!({
                "coefficient": coefficient, "count": count,
                "low_bits": low_bits, "high_minus_one_bits": high_bits,
            }),
            reference["fq_sites"][name],
            "Fq site {name}"
        );
    }
    assert_eq!(
        schedule.levels.sent_values(),
        610,
        "exponent GKR H values (Python model: {})",
        reference["exponent_h_values"]
    );

    let mut counts = [0; IntegerClass::COUNT];
    counts[IntegerClass::Mulw as usize] = 3;
    let word = plan(&IntegerShape { counts, log_T: 7 }, &BitzVersion::DEFAULT)
        .unwrap()
        .unwrap();
    assert_eq!(word.defect_bits, 64);
    let PrimeSource::Fixed { q0, .. } = word.schedule.prime else {
        panic!("the three-MULW bitz_staged plan must use q0");
    };
    assert_prime_bounds(&word.schedule, q0);
}

fn assert_prime_bounds(schedule: &Schedule, largest_q: u128) {
    let levels = schedule.levels.as_slice();
    assert_eq!(
        schedule.prime.r_max(),
        levels.iter().map(|level| level.r()).max().unwrap()
    );
    for level in levels {
        assert!(largest_q < 1u128 << (128 - level.r()), "{level:?}");
    }
}

// keep: (a) Planning admits a secp256k1 multiplication fixture
#[test]
fn bigint_fixture_admits_secp256k1_projection() {
    let shape = IntegerShape::secp256k1_mulmod(3, 4);
    let selected = plan(&shape, &BitzVersion::XBIGINT).unwrap().unwrap();
    assert_eq!(selected.defect_bits, 513);
    assert_eq!(selected.log_records, 2);
    assert_eq!(selected.layout.log_N, 12);
    assert_eq!(selected.fq_rows, 2);
    assert!(selected.guards);
    let PrimeSource::Sampled {
        projection_grind, ..
    } = selected.schedule.prime
    else {
        panic!("wide defects require a sampled prime");
    };
    assert!((1..=BITZ_PRIME_MAX_BITS).contains(&u32::from(projection_grind)));
    let (chunks, pointer_bits) = pointer_chunks_and_bits(4, 64, &BitzVersion::DEFAULT);
    assert_eq!(selected.pointer_chunks, Some(chunks));
    assert_eq!(selected.committed_bits, 3 * (513 + pointer_bits));
    let legacy = plan(&shape, &BitzVersion::DEFAULT).unwrap().unwrap();
    assert_eq!(legacy.pointer_chunks, None);
    assert_ne!(selected.fq_multiplications, legacy.fq_multiplications);
}

// keep: (c) The only check that ties each declared defect bound to the live arithmetic equations
#[test]
fn bigint_fixture_descriptors_keep_the_pinned_defect_bounds() {
    let (pairs, rest) = IntegerClass::BIGINT.as_chunks::<2>();
    assert_eq!(rest, []);
    for [multiply, inverse] in pairs {
        let multiply = multiply.bigint_descriptor().unwrap();
        let inverse = inverse.bigint_descriptor().unwrap();
        assert_eq!((multiply.logical_bits, multiply.defect_bits), (1281, 513));
        assert_eq!((inverse.logical_bits, inverse.defect_bits), (1024, 512));
    }

    for (ordinal, kind) in IntegerClass::BIGINT.into_iter().enumerate() {
        let arithmetic = IntegerClass::bigint_arithmetic(ordinal).unwrap();
        assert_eq!(arithmetic.ordinal(), ordinal);
        let descriptor = kind.bigint_descriptor().unwrap();
        assert_eq!(descriptor.word_bits, arithmetic.width(), "{kind:?}");
        assert_eq!(
            descriptor.logical_bits,
            arithmetic.logical_bits(),
            "{kind:?}"
        );
        assert_eq!(descriptor.advice_bits, arithmetic.hint_bits(), "{kind:?}");
        assert_eq!(
            u64::from(descriptor.defect_bits),
            arithmetic.residual_bits(),
            "{kind:?}"
        );
        assert_eq!(
            descriptor.fq_rows as usize,
            arithmetic.equations().len(),
            "{kind:?}"
        );
    }
}

/// A bigint class's wire id is `13 + flavour.index()`, with the slots in
/// catalogue order and `MULMOD` before `INVMOD` in each slot.
// keep: (d) Bigint class wire IDs follow catalogue order
#[test]
fn bigint_class_ids_follow_the_flavour_catalogue() {
    use binary_jolt_isa::BigintFlavour;
    let classes = [
        (IntegerClass::Secp256k1MulMod, 0, false, 13),
        (IntegerClass::Secp256k1InvMod, 0, true, 14),
        (IntegerClass::Secp256k1ScalarMulMod, 1, false, 15),
        (IntegerClass::Secp256k1ScalarInvMod, 1, true, 16),
        (IntegerClass::P256MulMod, 2, false, 17),
        (IntegerClass::P256InvMod, 2, true, 18),
        (IntegerClass::P256ScalarMulMod, 3, false, 19),
        (IntegerClass::P256ScalarInvMod, 3, true, 20),
        (IntegerClass::Bn254MulMod, 4, false, 21),
        (IntegerClass::Bn254InvMod, 4, true, 22),
    ];
    assert_eq!(BigintFlavour::all().count(), classes.len());
    for (class, slot, inverse, id) in classes {
        let flavour = BigintFlavour::from_slot(slot, inverse).unwrap();
        assert_eq!(class as usize, id, "{class:?}");
        let arithmetic = class.bigint().unwrap();
        assert_eq!(arithmetic.flavour(), flavour);
        assert_eq!(arithmetic.class_id(), id);
    }
}
