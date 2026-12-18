#![expect(
    clippy::unwrap_used,
    reason = "tests inspect registered geometry vectors"
)]

use super::{choice, log_ceil, Mode, PointerKind};
use crate::family::segments::Placement;
use crate::{Addon, Configuration, Layout};

// keep: (c) mirror pointer endpoints from the specification
#[test]
fn mirror_pointer_endpoints_match_spec() {
    for (kind, expected_one_digit, expected_six_digits) in [
        (PointerKind::F128, 4, 19),
        (PointerKind::Carryless, 3, 13),
        (PointerKind::KeccakA, 3, 13),
        (PointerKind::KeccakB, 3, 13),
        (PointerKind::KeccakC, 3, 13),
    ] {
        for (digits, expected) in [(1, expected_one_digit), (6, expected_six_digits)] {
            assert_eq!(
                choice(6, kind, 0, digits, Mode::Natural).map(|choice| choice.endpoints),
                Ok(expected),
                "{kind:?}, d={digits}"
            );
        }
    }
}

// keep: (c) ceiling log at zero and the integer width boundary
#[test]
fn ceil_log_handles_zero_and_u128_boundaries() {
    let cases: [(u128, u8); 7] = [
        (0, 0),
        (1, 0),
        (2, 1),
        (3, 2),
        (1_u128 << 127, 127),
        ((1_u128 << 127) + 1, 128),
        (u128::MAX, 128),
    ];
    for (value, expected) in cases {
        assert_eq!(log_ceil(value), expected);
    }
}

// keep: (a) production Keccak segments fit the supported trace geometry
#[test]
fn fixed_keccak_segments_fit_t25_b19_a26() {
    let layout = Layout::new_with_configuration(
        19,
        26,
        0,
        Configuration::RV64I
            .with(Addon::M)
            .with(Addon::Zicclsm)
            .with(Addon::Xkeccak),
    )
    .unwrap()
    .with_read_address_counts(6, 7)
    .unwrap();
    assert_eq!(layout.used_columns(), 220);
    let segments = [26, 26, 26, 26, 27, 25, 27, 25, 27, 25, 22];
    let placement = Placement::new(&layout, 25, &segments).unwrap();
    assert_eq!(placement.committed_sheets(), 1);
    assert_eq!(placement.log_rows(), 25);
    assert_eq!(placement.rects().len(), segments.len());
}
