use super::*;
use crate::admission::descriptor::{
    rows, xbigint_union_branches, ContinuationScope, Declaration, DomainError, PresentRecords,
    RegistrationDescriptor,
};
use crate::admission::Dimensions;
use crate::bitz::piop::{catalog_counts, BIGINT_CLASSES, INNER_DEGREE, OUTER_DEGREE};
use binary_jolt_arith::family::capacity::{RecordEntries, RecordEntry, RecordType};
use binary_jolt_isa::BigintFlavour;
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

fn xbigint_test_rows() -> [RegistrationDescriptor; 4] {
    let single =
        rows::fixture(Configuration::RV64I.with(Addon::M).with(Addon::Xbigint), 2).unwrap();
    let mut advice = single.fields().clone();
    advice.continuation_scope = ContinuationScope::SingleAdvised;
    let block = rows::scoped_eth_block(Configuration::ALL_ON.with(Addon::Xbigint)).unwrap();
    [
        single,
        RegistrationDescriptor::new(advice).unwrap(),
        block,
        rows::node().unwrap(),
    ]
}

fn integer_entries(
    m: &[u64; MOpcode::ALL.len()],
    b: &[u64; BIGINT_CLASSES],
    zero_live: bool,
) -> RecordEntries {
    let live = |cap| if zero_live { 0 } else { cap };
    RecordEntries::new(
        MOpcode::ALL
            .into_iter()
            .filter_map(|op| {
                let cap = u32::try_from(m[op as usize]).unwrap();
                (cap > 0)
                    .then(|| RecordEntry::new(RecordType::M(op), cap, Some(live(cap))).unwrap())
            })
            .chain(BigintFlavour::all().filter_map(|flavour| {
                let cap = u32::try_from(b[usize::from(flavour.index())]).unwrap();
                (cap > 0).then(|| {
                    RecordEntry::new(RecordType::Bigint(flavour), cap, Some(live(cap))).unwrap()
                })
            })),
    )
    .unwrap()
}

fn check_xbigint_row(
    row: &RegistrationDescriptor,
    log_T: u8,
    m: &[u64; MOpcode::ALL.len()],
    b: &[u64; BIGINT_CLASSES],
    expected: &Result<(), DomainError>,
    check_declarations: bool,
) {
    let dims = Dimensions {
        trace_bits: log_T,
        ram_bits: 20,
        bytecode_bits: 6,
    };
    assert_eq!(
        &row.check_capacities(log_T, &integer_entries(m, b, true)),
        expected
    );
    if check_declarations {
        assert_eq!(
            &row.check_capacities(log_T, &integer_entries(m, b, false)),
            expected
        );
        let declarations: Vec<Declaration> = row
            .fields()
            .record_domains
            .iter()
            .map(|domain| {
                let cap = match domain.key.record_type().unwrap() {
                    RecordType::M(op) => m[op as usize],
                    RecordType::Bigint(flavour) => b[usize::from(flavour.index())],
                    RecordType::GfMultiply(_)
                    | RecordType::Keccak(_)
                    | RecordType::CarrylessMultiply(_)
                    | RecordType::StraddleLoad(_)
                    | RecordType::StraddleStore(_) => 0,
                };
                Declaration {
                    key: domain.key,
                    key_log_rows_max: domain.key_log_rows_max,
                    present: (cap > 0).then(|| PresentRecords {
                        log_rows: cap.next_power_of_two().ilog2() as u8,
                        real_records: cap,
                    }),
                    sponge: None,
                }
            })
            .collect();
        assert_eq!(
            &row.validate_declarations(&declarations, dims).map(drop),
            expected
        );
    }
}

fn check_xbigint_rows(
    rows: &[RegistrationDescriptor; 4],
    log_T: u8,
    m: &[u64; MOpcode::ALL.len()],
    b: &[u64; BIGINT_CLASSES],
    expected: Result<(), DomainError>,
    check_declarations: bool,
) {
    for (idx, row) in rows.iter().enumerate() {
        if idx == 3 && log_T > 26 {
            continue;
        }
        check_xbigint_row(row, log_T, m, b, &expected, check_declarations);
    }
}

const BRANCH_U1: u8 = 1;
const BRANCH_U2: u8 = 1 << 1;
const BRANCH_U3: u8 = 1 << 2;
const BRANCH_U4: u8 = 1 << 3;
const BRANCH_U5: u8 = 1 << 4;
const BRANCH_U6: u8 = 1 << 5;
const BRANCH_U7: u8 = 1 << 6;

fn union_branch_mask(m: &[u64; MOpcode::ALL.len()], b: &[u64; BIGINT_CLASSES]) -> u8 {
    xbigint_union_branches(m, b)
        .unwrap()
        .into_iter()
        .enumerate()
        .fold(0_u8, |mask, (idx, passes)| mask | (u8::from(passes) << idx))
}

fn m_single(op: MOpcode, n: u64) -> [u64; MOpcode::ALL.len()] {
    let mut arr = [0_u64; MOpcode::ALL.len()];
    arr[op as usize] = n;
    arr
}

fn b_single(ordinal: usize, n: u64) -> [u64; BIGINT_CLASSES] {
    let mut arr = [0_u64; BIGINT_CLASSES];
    arr[ordinal] = n;
    arr
}

// keep: (e) Xbigint union record law isolates the six non-redundant arms (U1..U6) at their boundaries, checks redundant U7 before the OR, and preserves downward closure
#[test]
fn xbigint_joint_record_law_thresholds_and_downward_closure() {
    let rows = xbigint_test_rows();
    let eth26_m = [5_242_880, 1, 1, 5_242_880, 1, 16_384, 1, 112, 1, 1, 4, 1, 1];
    let eth26_b = [917_504, 384, 3_072, 384, 5_120, 2, 2, 1, 458_752, 160];

    let mut r4c2_ok_m = [(1_u64 << 15) - 1; 13];
    r4c2_ok_m[MOpcode::MULW as usize] = 1 << 24;
    r4c2_ok_m[MOpcode::REMUW as usize] = (1 << 14) - 1;
    let mut r4c2_ok_b = [(1_u64 << 14) - 1; 10];
    r4c2_ok_b[0] = (1 << 21) - 1;
    let mut r4c2_bad_m = r4c2_ok_m;
    r4c2_bad_m[MOpcode::REMUW as usize] = (1 << 15) - 1;

    let mut r4c3_ok_m = [(1_u64 << 9) - 1; 13];
    r4c3_ok_m[MOpcode::MULW as usize] = 1 << 24;
    let mut r4c3_ok_b = [(1_u64 << 9) - 1; 10];
    r4c3_ok_b[0] = 1 << 23;
    for slot in &mut r4c3_ok_b[6..10] {
        *slot = (1 << 8) - 1;
    }
    let mut r4c3_bad_b = r4c3_ok_b;
    r4c3_bad_b[6] = (1 << 9) - 1;

    for (log_T, m, b, nonempty) in [
        (16_u8, [0; 13], [0; 10], false),
        (16, m_single(MOpcode::MULW, 1), [0; 10], true),
        (16, [0; 13], b_single(0, 1), true),
        (
            26,
            m_single(MOpcode::MULW, (1 << 25) - 8),
            b_single(1, 1),
            true,
        ),
        (
            24,
            m_single(MOpcode::REM, 1 << 22),
            b_single(0, 1 << 22),
            true,
        ),
        (26, m_single(MOpcode::REM, 1 << 26), [0; 10], true),
        (27, m_single(MOpcode::MUL, 1 << 27), [0; 10], true),
        (27, m_single(MOpcode::MULW, 1 << 27), [0; 10], true),
        (25, [0; 13], b_single(1, 1 << 25), true),
        (24, [0; 13], b_single(0, 1 << 24), true),
        (26, eth26_m, eth26_b, true),
        (26, [(1 << 22) - 1; 13], [0; 10], true),
        (23, [(1 << 16) - 1; 13], [(1 << 19) - 1; 10], true),
    ] {
        check_xbigint_rows(&rows, log_T, &m, &b, Ok(()), true);
        assert_eq!(
            plan_bigint_records(&m, &b, log_T).unwrap().is_some(),
            nonempty
        );
    }

    for (log_T, m, b, resource) in [
        (
            27_u8,
            m_single(MOpcode::REM, (1 << 26) + 1),
            [0; 10],
            "M capacities",
        ),
        (
            28,
            m_single(MOpcode::MUL, (1 << 27) + 1),
            [0; 10],
            "M capacities",
        ),
        (
            28,
            m_single(MOpcode::MULW, (1 << 27) + 1),
            [0; 10],
            "M capacities",
        ),
        (
            28,
            m_single(MOpcode::DIVUW, (1 << 27) + 1),
            [0; 10],
            "M capacities",
        ),
        (26, [0; 13], b_single(1, (1 << 25) + 1), "bigint records"),
        (25, [0; 13], b_single(0, (1 << 24) + 1), "bigint records"),
        (
            28,
            m_single(MOpcode::DIVUW, 1 << 27),
            b_single(1, 1),
            "bigint records",
        ),
    ] {
        check_xbigint_rows(
            &rows,
            log_T,
            &m,
            &b,
            Err(DomainError::Resource(resource)),
            true,
        );
    }

    // Six isolatable arms (U1..U6): exactly the named arm holds at equality and none after
    // the minimal attainable step. U7 is redundant (subsumed by U3) and tested directly below.
    let mut u1_eq_m = [65_535_u64; 13];
    u1_eq_m[MOpcode::MULW as usize] = 26_289_665;
    u1_eq_m[MOpcode::DIVUW as usize] = 65_644;
    let u1_eq_b = [65_535_u64; 10];
    let mut u1_over_m = u1_eq_m;
    u1_over_m[MOpcode::MULW as usize] -= 1;
    u1_over_m[MOpcode::DIVUW as usize] += 1;

    let mut u2_eq_m = [4_095_u64; 13];
    u2_eq_m[MOpcode::MULW as usize] = 66_654_817;
    u2_eq_m[MOpcode::DIVUW as usize] = 4_204;
    let u2_eq_b = [4_095_u64; 10];
    let mut u2_over_m = u2_eq_m;
    u2_over_m[MOpcode::MULW as usize] -= 1;
    u2_over_m[MOpcode::DIVUW as usize] += 1;

    // One extra MULW (+128 widened bits) is the closest attainable excess above W = 2^35.
    let u3_wide_eq_m = m_single(MOpcode::REM, 1 << 24);
    let mut u3_wide_over_m = u3_wide_eq_m;
    u3_wide_over_m[MOpcode::MULW as usize] = 1;
    let u3_wide_b = b_single(0, 3 << 22);

    let mut u6_eq_m = [1_048_575_u64; 13];
    u6_eq_m[MOpcode::MULW as usize] = 112_394_156;
    u6_eq_m[MOpcode::DIVUW as usize] = 1_048_679;
    let mut u6_over_m = u6_eq_m;
    u6_over_m[MOpcode::MULW as usize] -= 1;
    u6_over_m[MOpcode::DIVUW as usize] += 1;

    let u4_eq_m = [65_535_u64; 13];
    let mut u4_eq_b = [524_287_u64; 10];
    u4_eq_b[1] = 2_818_070;
    let mut u4_over_b = u4_eq_b;
    u4_over_b[1] += 1;

    let mut u5_eq_m = [262_143_u64; 13];
    u5_eq_m[MOpcode::REM as usize] = 63_963_148;
    let mut u5_over_m = u5_eq_m;
    u5_over_m[MOpcode::REM as usize] += 1;

    for (branch, log_T, eq_m, eq_b, over_m, over_b, resource) in [
        (
            BRANCH_U1,
            26_u8,
            u1_eq_m,
            u1_eq_b,
            u1_over_m,
            u1_eq_b,
            "bigint records",
        ),
        (
            BRANCH_U2,
            26,
            u2_eq_m,
            u2_eq_b,
            u2_over_m,
            u2_eq_b,
            "bigint records",
        ),
        (
            BRANCH_U2,
            25,
            r4c2_ok_m,
            r4c2_ok_b,
            r4c2_bad_m,
            r4c2_ok_b,
            "bigint records",
        ),
        (
            BRANCH_U3,
            25,
            r4c3_ok_m,
            r4c3_ok_b,
            r4c3_ok_m,
            r4c3_bad_b,
            "bigint records",
        ),
        (
            BRANCH_U3,
            26,
            u3_wide_eq_m,
            u3_wide_b,
            u3_wide_over_m,
            u3_wide_b,
            "bigint records",
        ),
        (
            BRANCH_U4,
            24,
            u4_eq_m,
            u4_eq_b,
            u4_eq_m,
            u4_over_b,
            "bigint records",
        ),
        (
            BRANCH_U5,
            27,
            u5_eq_m,
            [0; 10],
            u5_over_m,
            [0; 10],
            "M capacities",
        ),
        (
            BRANCH_U6,
            27,
            u6_eq_m,
            [0; 10],
            u6_over_m,
            [0; 10],
            "M capacities",
        ),
    ] {
        assert_eq!(union_branch_mask(&eq_m, &eq_b), branch);
        assert_eq!(union_branch_mask(&over_m, &over_b), 0);
        check_xbigint_rows(&rows, log_T, &eq_m, &eq_b, Ok(()), true);
        assert!(plan_bigint_records(&eq_m, &eq_b, log_T).unwrap().is_some());
        check_xbigint_rows(
            &rows,
            log_T,
            &over_m,
            &over_b,
            Err(DomainError::Resource(resource)),
            true,
        );
    }

    // Redundant arm U7 (S_M = 0, L_B <= 2^34) implies U3 (z <= 204 < 232 and W <= 2 * L_B <= 2^35).
    // Check the production branch Boolean before the OR at exact equality (pure InvMod 2^24),
    // at +1 logical bit ((769, 2^24 - 962) where 1281 * 769 = 1024 * 962 + 1), and with nonzero M.
    let u7_eq_b = b_single(1, 1 << 24);
    assert_eq!(union_branch_mask(&[0; 13], &u7_eq_b), BRANCH_U3 | BRANCH_U7);
    check_xbigint_rows(&rows, 24, &[0; 13], &u7_eq_b, Ok(()), true);
    assert!(plan_bigint_records(&[0; 13], &u7_eq_b, 24)
        .unwrap()
        .is_some());

    let mut u7_over_b = [0_u64; BIGINT_CLASSES];
    u7_over_b[0] = 769;
    u7_over_b[1] = (1 << 24) - 962;
    assert_eq!(union_branch_mask(&[0; 13], &u7_over_b), BRANCH_U3);
    check_xbigint_rows(&rows, 24, &[0; 13], &u7_over_b, Ok(()), true);
    assert!(plan_bigint_records(&[0; 13], &u7_over_b, 24)
        .unwrap()
        .is_some());

    assert_eq!(
        union_branch_mask(&m_single(MOpcode::MULW, 1), &u7_eq_b),
        BRANCH_U3
    );

    // Downward closure across family disappearance preserves admission and a plan.
    for (log_T, m, b) in [(26_u8, u2_eq_m, u2_eq_b), (24, u4_eq_m, u4_eq_b)] {
        check_xbigint_rows(&rows, log_T, &[0; 13], &b, Ok(()), true);
        assert!(plan_bigint_records(&[0; 13], &b, log_T).unwrap().is_some());
        check_xbigint_rows(&rows, log_T, &m, &[0; 10], Ok(()), true);
        assert!(plan_bigint_records(&m, &[0; 10], log_T).unwrap().is_some());
    }

    // Mask 32 (RV64I + Xbigint, no M) pure bigint cases with unused capacity (zero live count).
    let mask32 = Configuration::RV64I.with(Addon::Xbigint);
    let mask32_single = rows::fixture(mask32, 2).unwrap();
    let mut mask32_advice_fields = mask32_single.fields().clone();
    mask32_advice_fields.continuation_scope = ContinuationScope::SingleAdvised;
    let mask32_advice = RegistrationDescriptor::new(mask32_advice_fields).unwrap();
    for (log_T, ordinal, cap, expected) in [
        (25_u8, 1_usize, 1_u64 << 25, Ok(())),
        (24, 0, 1 << 24, Ok(())),
        (
            26,
            1,
            (1 << 25) + 1,
            Err(DomainError::Resource("bigint records")),
        ),
        (
            25,
            0,
            (1 << 24) + 1,
            Err(DomainError::Resource("bigint records")),
        ),
        (
            27,
            1,
            (1 << 26) + 1,
            Err(DomainError::Resource("bigint records")),
        ),
        (27, 1, 5 << 24, Err(DomainError::Resource("bigint records"))),
        (
            28,
            0,
            53_645_181,
            Err(DomainError::Resource("bigint records")),
        ),
    ] {
        let b = b_single(ordinal, cap);
        for row in [&mask32_single, &mask32_advice] {
            check_xbigint_row(row, log_T, &[0; 13], &b, &expected, true);
        }
        if expected.is_ok() {
            assert!(plan_bigint_records(&[0; 13], &b, log_T).unwrap().is_some());
        }
    }

    // Non-Xbigint masks keep the outer S_M <= 2^27 check unchanged.
    let non_xbigint = rows::fixture(Configuration::RV64I.with(Addon::M), 2).unwrap();
    let cap23 = 1_u64 << 23;
    let dense_divw = MOpcode::ALL.map(|op| {
        if op == MOpcode::DIVW {
            cap23
        } else {
            cap23 - 1
        }
    });
    assert_eq!(
        non_xbigint.check_capacities(27, &integer_entries(&dense_divw, &[0; 10], true)),
        Ok(())
    );
    for (log_T, op, cap, expected) in [
        (27_u8, MOpcode::REM, 1_u32 << 27, Ok(())),
        (28, MOpcode::MUL, 1 << 27, Ok(())),
        (
            28,
            MOpcode::MUL,
            (1 << 27) + 1,
            Err(DomainError::Resource("M capacities")),
        ),
        (
            28,
            MOpcode::MULW,
            (1 << 27) + 1,
            Err(DomainError::Resource("M capacities")),
        ),
    ] {
        let entries =
            RecordEntries::new([RecordEntry::new(RecordType::M(op), cap, Some(0)).unwrap()])
                .unwrap();
        assert_eq!(non_xbigint.check_capacities(log_T, &entries), expected);
    }
}

// keep: (c) record law refuses all XBIGINT planner failure witnesses while retaining direct planner diagnostics
#[test]
fn xbigint_joint_record_law_refuses_all_planner_failure_witnesses() {
    use super::super::{plan_selected, present_classes, Present};

    let rows = xbigint_test_rows();
    let assert_model_min =
        |log_T: u8, m: &[u64; 13], b: &[u64; 10], products: u64, minimum: u64| {
            let result = plan_selected(
                || {
                    let mut present = Present::all(&catalog_counts(m))?;
                    for (class, count) in present_classes(IntegerClass::BIGINT, b) {
                        present.push(Present::bigint(class, count)?);
                    }
                    Ok(present)
                },
                log_T,
                &BitzVersion::XBIGINT,
                None,
                |request, version| {
                    assert_eq!(request.fq_multiplications, products);
                    let mut tight = *version;
                    tight.work_budget = minimum - 1;
                    assert!(request.model_plan(&tight)?.is_none());
                    tight.work_budget = minimum;
                    assert_eq!(request.model_plan(&tight)?.unwrap().work, minimum);
                    request.plan(version)
                },
            );
            assert_eq!(result, Err(PlanError::NoSchedule));
        };

    let mut m_75m = [(1_u64 << 22) - 1; 13];
    for op in [
        MOpcode::MUL,
        MOpcode::DIV,
        MOpcode::DIVU,
        MOpcode::REM,
        MOpcode::REMU,
    ] {
        m_75m[op as usize] = (1 << 23) - 1;
    }
    let mut m_71m = [(1_u64 << 22) - 1; 13];
    m_71m[MOpcode::REM as usize] += 1 << 24;
    m_71m[MOpcode::DIV as usize] += 1 << 19;
    let cap23 = 1_u64 << 23;
    let dense_divw = MOpcode::ALL.map(|op| {
        if op == MOpcode::DIVW {
            cap23
        } else {
            cap23 - 1
        }
    });
    let mut dense_remw = [0_u64; 13];
    for op in [
        MOpcode::MULW,
        MOpcode::DIVW,
        MOpcode::DIVUW,
        MOpcode::REMW,
        MOpcode::REMUW,
    ] {
        dense_remw[op as usize] = (1 << 25) - 1;
    }
    let mut dense_remuw = dense_remw;
    dense_remw[MOpcode::REMW as usize] = (1 << 27) - 1;
    dense_remuw[MOpcode::REMUW as usize] = (1 << 27) - 1;

    let mut b_n35 = [(1_u64 << 17) - 1; 10];
    b_n35[1] = 33_389_953 - 9 * ((1 << 17) - 1);
    let mix_m = [(1_u64 << 18) - 1; 13];
    let mut mix_n33_b = [(1_u64 << 19) - 1; 10];
    mix_n33_b[1] = 2_297_356;
    let mut mix_s24_k20_b = [(1_u64 << 20) - 1; 10];
    mix_s24_k20_b[0] += (1 << 24) - mix_m.iter().sum::<u64>() - mix_s24_k20_b.iter().sum::<u64>();
    let mut mix_s24_k18_b = [(1_u64 << 18) - 1; 10];
    mix_s24_k18_b[0] += (1 << 24) - mix_m.iter().sum::<u64>() - mix_s24_k18_b.iter().sum::<u64>();

    for (log_T, m, b, resource, products, minimum) in [
        (
            27_u8,
            m_single(MOpcode::REM, 1 << 27),
            [0; 10],
            "M capacities",
            282_u64,
            144_929_u64,
        ),
        (
            28,
            m_single(MOpcode::MUL, 1 << 28),
            [0; 10],
            "M capacities",
            232,
            143_002,
        ),
        (27, m_75m, [0; 10], "M capacities", 16_551, 131_874),
        (27, m_71m, [0; 10], "M capacities", 16_219, 131_430),
        (27, dense_divw, [0; 10], "M capacities", 16_811, 132_301),
        (28, dense_remw, [0; 10], "M capacities", 7_682, 137_061),
        (28, dense_remuw, [0; 10], "M capacities", 7_680, 137_091),
        (
            25,
            [0; 13],
            b_single(0, 1 << 25),
            "bigint records",
            399,
            143_184,
        ),
        (
            26,
            [0; 13],
            b_single(0, 53_645_180),
            "bigint records",
            2_452,
            146_581,
        ),
        (
            26,
            [0; 13],
            b_single(1, 1 << 26),
            "bigint records",
            345,
            143_126,
        ),
        (25, [0; 13], b_n35, "bigint records", 17_331, 131_203),
        (24, mix_m, mix_n33_b, "bigint records", 35_786, 131_328),
        (24, mix_m, mix_s24_k20_b, "bigint records", 30_494, 132_576),
        (24, mix_m, mix_s24_k18_b, "bigint records", 23_211, 142_619),
    ] {
        check_xbigint_rows(
            &rows,
            log_T,
            &m,
            &b,
            Err(DomainError::Resource(resource)),
            false,
        );
        assert_eq!(
            plan_bigint_records(&m, &b, log_T),
            Err(PlanError::NoSchedule)
        );
        assert_model_min(log_T, &m, &b, products, minimum);
    }

    let mut raised = dense_divw;
    raised[MOpcode::REMUW as usize] = cap23;
    check_xbigint_rows(
        &rows,
        27,
        &raised,
        &[0; 10],
        Err(DomainError::Resource("M capacities")),
        false,
    );
    assert_eq!(
        plan_bigint_records(&raised, &[0; 10], 27)
            .unwrap()
            .unwrap()
            .schedule
            .work,
        130_567
    );
    let remw28 = m_single(MOpcode::REMW, 1 << 28);
    check_xbigint_rows(
        &rows,
        28,
        &remw28,
        &[0; 10],
        Err(DomainError::Resource("M capacities")),
        false,
    );
    assert!(plan_bigint_records(&remw28, &[0; 10], 28)
        .unwrap()
        .is_some());
    let mul24_over = b_single(0, (1 << 24) + 1);
    check_xbigint_rows(
        &rows,
        25,
        &[0; 13],
        &mul24_over,
        Err(DomainError::Resource("bigint records")),
        false,
    );
    assert!(plan_bigint_records(&[0; 13], &mul24_over, 25)
        .unwrap()
        .is_some());

    let overflow = Err(PlanError::LayoutTooLarge {
        needed: 37,
        limit: 36,
    });
    for (log_T, m, b) in [
        (26_u8, [0; 13], b_single(0, 53_645_181)),
        (27, [0; 13], b_single(1, (1 << 26) + 1)),
        (27, [0; 13], b_single(1, 5 << 24)),
        (26, m_single(MOpcode::REM, 4), b_single(0, 53_645_180)),
    ] {
        check_xbigint_rows(
            &rows,
            log_T,
            &m,
            &b,
            Err(DomainError::Resource("bigint records")),
            false,
        );
        assert_eq!(plan_bigint_records(&m, &b, log_T), overflow);
    }
}

// keep: (c) record-law completeness is arithmetic-only; an admitted vector can select a 12-level plan above the CUDA 8-level writer guard
#[test]
fn xbigint_admitted_plan_can_exceed_cuda_eight_level_limit() {
    let row = rows::fixture(Configuration::RV64I.with(Addon::M).with(Addon::Xbigint), 2).unwrap();
    let m = [511_u64; 13];
    let mut b = [511_u64; 10];
    b[0] += (1 << 24) - (1 << 20);
    assert_eq!(
        row.check_capacities(24, &integer_entries(&m, &b, false)),
        Ok(())
    );
    let planned = plan_bigint_records(&m, &b, 24).unwrap().unwrap();
    assert_eq!(planned.schedule.levels.len(), 12);
    assert_eq!(planned.schedule.work, 130_421);
}
