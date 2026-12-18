//! Layout identities pinned across trace sizes and family occupancies.

#![expect(
    clippy::unwrap_used,
    reason = "tests decode trusted oracle output and assert success"
)]

use std::ops::RangeInclusive;

use binary_jolt_arith::balanced_widths;
use binary_jolt_arith::family::planner::{
    canonical_layout, compile, Mode, PlannerError, PointerKind, Shape,
};
use proptest::prelude::*;

#[derive(Clone, Copy)]
enum GridFamily {
    Binary,
    Keccak,
    Carryless,
}

// keep: (d) the canonical selectors and sheet count are pinned on the shape grid
#[test]
fn canonical_layout_is_pinned_on_the_shape_grid() {
    type LayoutTuple = (u8, u8, &'static [u8], u64);
    // Every exponent in the range has the same layout. The selector adds 16 for compact
    // mode. Natural mode records the digit count alone.
    let cases: &[(GridFamily, u8, RangeInclusive<u8>, LayoutTuple)] = &[
        (GridFamily::Binary, 20, 0..=15, (5, 5, &[3, 3], 1)),
        (GridFamily::Binary, 20, 16..=16, (5, 5, &[4, 4], 1)),
        (GridFamily::Binary, 20, 17..=17, (6, 6, &[4, 4], 1)),
        (GridFamily::Binary, 20, 18..=18, (7, 7, &[4, 5], 1)),
        (GridFamily::Keccak, 20, 14..=14, (5, 5, &[3, 3, 3], 1)),
        (GridFamily::Keccak, 20, 15..=15, (5, 5, &[4, 4, 4], 1)),
        (GridFamily::Keccak, 20, 16..=16, (5, 6, &[4, 4, 4], 1)),
        (GridFamily::Keccak, 20, 17..=17, (7, 7, &[4, 4, 4], 1)),
        (GridFamily::Keccak, 20, 18..=18, (10, 10, &[6, 6, 6], 1)),
        (GridFamily::Keccak, 20, 19..=19, (6, 7, &[4, 4, 4], 2)),
        (GridFamily::Binary, 22, 0..=15, (5, 5, &[3, 3], 1)),
        (GridFamily::Binary, 22, 16..=17, (5, 5, &[4, 4], 1)),
        (GridFamily::Binary, 22, 18..=18, (5, 6, &[4, 4], 1)),
        (GridFamily::Binary, 22, 19..=19, (6, 7, &[4, 4], 1)),
        (GridFamily::Binary, 22, 20..=20, (7, 8, &[5, 5], 1)),
        (GridFamily::Keccak, 22, 14..=14, (5, 5, &[3, 3, 3], 1)),
        (GridFamily::Keccak, 22, 15..=16, (5, 5, &[4, 4, 4], 1)),
        (GridFamily::Keccak, 22, 17..=17, (5, 5, &[4, 4, 5], 1)),
        (GridFamily::Keccak, 22, 18..=18, (6, 6, &[4, 4, 4], 1)),
        (GridFamily::Keccak, 22, 19..=19, (7, 7, &[4, 5, 5], 1)),
        (GridFamily::Keccak, 22, 20..=20, (10, 10, &[7, 7, 7], 1)),
        (GridFamily::Keccak, 22, 21..=21, (7, 7, &[4, 5, 5], 2)),
        (GridFamily::Binary, 24, 0..=0, (5, 5, &[4, 4], 1)),
        (GridFamily::Binary, 24, 1..=13, (5, 5, &[3, 3], 1)),
        (GridFamily::Binary, 24, 14..=19, (5, 5, &[4, 4], 1)),
        (GridFamily::Binary, 24, 20..=20, (5, 6, &[4, 4], 1)),
        (GridFamily::Binary, 24, 21..=21, (6, 6, &[5, 5], 1)),
        (GridFamily::Binary, 24, 22..=22, (7, 7, &[6, 6], 1)),
        (GridFamily::Keccak, 24, 14..=18, (5, 5, &[4, 4, 4], 1)),
        (GridFamily::Keccak, 24, 19..=19, (5, 6, &[4, 4, 4], 1)),
        (GridFamily::Keccak, 24, 20..=20, (6, 6, &[4, 4, 5], 1)),
        (GridFamily::Keccak, 24, 21..=21, (7, 7, &[5, 5, 6], 1)),
        (GridFamily::Keccak, 24, 22..=22, (10, 10, &[8, 8, 8], 1)),
        (GridFamily::Keccak, 24, 23..=23, (7, 8, &[5, 5, 5], 2)),
        (GridFamily::Binary, 25, 0..=2, (5, 5, &[4, 4], 1)),
        (GridFamily::Binary, 25, 3..=12, (5, 5, &[3, 3], 1)),
        (GridFamily::Binary, 25, 13..=20, (5, 5, &[4, 4], 1)),
        (GridFamily::Binary, 25, 21..=21, (5, 6, &[4, 5], 1)),
        (GridFamily::Binary, 25, 22..=22, (6, 6, &[5, 5], 1)),
        (GridFamily::Binary, 25, 23..=23, (7, 8, &[6, 6], 1)),
        (GridFamily::Keccak, 25, 14..=19, (5, 5, &[4, 4, 4], 1)),
        (GridFamily::Keccak, 25, 20..=20, (5, 5, &[5, 5, 5], 1)),
        (GridFamily::Keccak, 25, 21..=21, (6, 6, &[4, 5, 5], 1)),
        (GridFamily::Keccak, 25, 22..=22, (7, 7, &[5, 6, 6], 1)),
        (GridFamily::Keccak, 25, 23..=23, (10, 10, &[8, 8, 25], 1)),
        (GridFamily::Keccak, 25, 24..=24, (7, 8, &[5, 5, 6], 2)),
        (GridFamily::Binary, 26, 0..=4, (5, 5, &[4, 4], 1)),
        (GridFamily::Binary, 26, 5..=11, (5, 5, &[3, 3], 1)),
        (GridFamily::Binary, 26, 12..=20, (5, 5, &[4, 4], 1)),
        (GridFamily::Binary, 26, 21..=21, (5, 5, &[4, 5], 1)),
        (GridFamily::Binary, 26, 22..=22, (5, 6, &[5, 5], 1)),
        (GridFamily::Binary, 26, 23..=23, (6, 7, &[5, 5], 1)),
        (GridFamily::Binary, 26, 24..=24, (8, 9, &[6, 6], 1)),
        (GridFamily::Keccak, 26, 14..=20, (5, 5, &[4, 4, 4], 1)),
        (GridFamily::Keccak, 26, 21..=21, (5, 5, &[5, 5, 6], 1)),
        (GridFamily::Keccak, 26, 22..=22, (6, 6, &[5, 5, 5], 1)),
        (GridFamily::Keccak, 26, 23..=23, (7, 7, &[6, 6, 6], 1)),
        (GridFamily::Keccak, 26, 24..=24, (10, 11, &[9, 9, 9], 1)),
        (GridFamily::Keccak, 26, 25..=25, (6, 7, &[6, 6, 6], 2)),
        (GridFamily::Carryless, 31, 28..=28, (5, 6, &[6], 1)),
    ];

    let cases = cases
        .iter()
        .flat_map(|(family, trace_bits, exponents, expected)| {
            exponents
                .clone()
                .map(move |exponent| (*family, *trace_bits, exponent, *expected))
        });
    for (family, trace_bits, exponent, expected) in cases {
        let (families, fixed) = match family {
            GridFamily::Binary => (
                vec![
                    (PointerKind::F128, exponent),
                    (PointerKind::Carryless, exponent),
                ],
                vec![],
            ),
            GridFamily::Keccak => (
                vec![
                    (PointerKind::KeccakA, exponent),
                    (PointerKind::KeccakB, exponent),
                    (PointerKind::KeccakC, exponent),
                ],
                [6, 6, 6, 6, 2].map(|extra| exponent + extra).to_vec(),
            ),
            GridFamily::Carryless => (vec![(PointerKind::Carryless, exponent)], vec![]),
        };
        let shape = Shape {
            trace_bits,
            bytecode_bits: 20,
            ram_bits: 20,
            families,
            fixed,
        };
        let plan = canonical_layout(&shape).unwrap();
        let selectors: Vec<_> = plan
            .choices
            .iter()
            .map(|choice| choice.digits + 16 * u8::from(choice.mode == Mode::Compact))
            .collect();
        assert_eq!(
            (
                plan.native.bytecode_digits,
                plan.native.ram_digits,
                selectors.as_slice(),
                plan.sheets
            ),
            expected,
            "{shape:?}",
        );
    }
}

// keep: (a) geometry admission accepts feasible noncanonical plans
#[test]
fn admission_geometry_accepts_legal_nonoptimal_plan() {
    let shape = Shape {
        trace_bits: 22,
        bytecode_bits: 20,
        ram_bits: 20,
        families: vec![(PointerKind::Carryless, 9), (PointerKind::F128, 18)],
        fixed: vec![],
    };
    let selected = canonical_layout(&shape).unwrap();
    let other = compile(&shape, 10, 10, &[(7, Mode::Compact), (7, Mode::Compact)]).unwrap();
    assert_ne!(selected.native, other.native);
    assert_eq!(other.choices[0].kind, PointerKind::F128);
    assert_eq!(other.choices[1].kind, PointerKind::Carryless);
    assert!(other.sheets >= 1);
}

// keep: (e) planner rejects malformed domains and selectors
#[test]
fn rejects_invalid_domains_and_selectors() {
    let mut shape = Shape {
        trace_bits: 22,
        bytecode_bits: 20,
        ram_bits: 20,
        families: vec![(PointerKind::F128, 18)],
        fixed: vec![],
    };
    assert!(matches!(
        compile(&shape, 2, 5, &[(5, Mode::Natural)]),
        Err(PlannerError::Digits { maximum: 8, .. })
    ));
    assert!(matches!(
        compile(&shape, 5, 5, &[(1, Mode::Natural)]),
        Err(PlannerError::Digits { maximum: 12, .. })
    ));
    assert!(matches!(
        compile(&shape, 5, 5, &[]),
        Err(PlannerError::SelectorLength { .. })
    ));
    shape.families.push((PointerKind::F128, 9));
    assert!(matches!(
        canonical_layout(&shape),
        Err(PlannerError::Duplicate { .. })
    ));
    assert_eq!(shape.families.pop(), Some((PointerKind::F128, 9)));
    shape.families[0].1 = 32;
    for log_t in [32, 33, u8::MAX] {
        shape.trace_bits = log_t;
        assert_eq!(
            canonical_layout(&shape),
            Err(PlannerError::TraceExponentTooLarge { log_t })
        );
    }
}

// keep: (a) empty-family plans balance both address spaces
#[test]
fn family_free_balances_native_widths() {
    let shape = Shape {
        trace_bits: 22,
        bytecode_bits: 18,
        ram_bits: 19,
        families: vec![],
        fixed: vec![],
    };
    let plan = canonical_layout(&shape).unwrap();
    assert_eq!(
        plan.native.bytecode_widths,
        balanced_widths(18, usize::from(plan.native.bytecode_digits)).unwrap()
    );
    assert_eq!(
        plan.native.ram_widths,
        balanced_widths(19, usize::from(plan.native.ram_digits)).unwrap()
    );
    assert_eq!(plan.sheets, 1);
    assert_eq!(plan.choices, Vec::new());
}

proptest! {
    // keep: (e) arbitrary public dimensions produce a plan or a typed refusal
    #[test]
    fn canonical_layout_admits_or_refuses_arbitrary_dimensions(
        (trace_bits, bytecode_bits, ram_bits, family_bits, fixed_bits) in any::<(u8, u8, u8, u8, u8)>(),
    ) {
        let shape = Shape {
            trace_bits,
            bytecode_bits,
            ram_bits,
            families: vec![(PointerKind::Carryless, family_bits)],
            fixed: vec![fixed_bits],
        };
        match canonical_layout(&shape) {
            Err(PlannerError::TraceExponentTooLarge { .. }) => prop_assert!(trace_bits > 31),
            Err(PlannerError::Exponent { bits, maximum }) => prop_assert!(bits > maximum),
            Err(PlannerError::NoCommonPlan | PlannerError::Capacity) | Ok(_) => {
                prop_assert!(trace_bits <= 31);
                prop_assert!(bytecode_bits <= 32 && ram_bits <= 32 && family_bits <= 32);
                prop_assert!(fixed_bits <= 48);
            }
            result => prop_assert!(false, "{result:?}"),
        }
    }
}

// keep: (e) planner rejects malformed stored widths
#[test]
fn native_layout_rejects_malformed_stored_widths() {
    use binary_jolt_arith::{Layout, LayoutError};

    let base = Layout::new(20, 20, 0).unwrap();
    let shape = Shape {
        trace_bits: 8,
        bytecode_bits: 20,
        ram_bits: 20,
        families: vec![],
        fixed: vec![],
    };
    let native = canonical_layout(&shape).unwrap().native;
    let widths = |first: u8| {
        let mut widths = native.bytecode_widths.clone();
        *widths.first_mut().unwrap() = first;
        widths
    };
    let digits = native.bytecode_digits;
    for (bytecode_digits, bytecode_widths, expected) in [
        (digits, widths(0), "read_address_chunk_bits"),
        (digits, widths(7), "read_address_chunk_bits"),
        (digits, widths(u8::MAX), "read_address_chunk_bits"),
        (digits, widths(3), "read_address_bits"),
        (0, native.bytecode_widths.clone(), "read_address_chunks"),
        (13, vec![1; 13], "read_address_chunks"),
    ] {
        let mut malformed = native.clone();
        malformed.bytecode_digits = bytecode_digits;
        malformed.bytecode_widths = bytecode_widths;
        assert!(matches!(
            malformed.layout(&base),
            Err(LayoutError::LogSizeOutOfRange { name, .. }) if name == expected
        ));
    }
    let wide_base = Layout::new(24, 32, 0).unwrap();
    let mut overflowing = native;
    overflowing.bytecode_digits = 4;
    overflowing.bytecode_widths = vec![6, 6, 6, 6];
    overflowing.ram_digits = 6;
    overflowing.ram_widths = vec![6, 6, 5, 5, 5, 5];
    assert!(matches!(
        overflowing.layout(&wide_base),
        Err(LayoutError::BitsRowOverflow { .. })
    ));
}
