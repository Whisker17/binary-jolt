use super::{
    lane_entry, routed_columns, theta_power, LaneEntry, LaneFailure, LaneForm, LaneValues,
    LANE_COMPONENTS, LANE_ROWS,
};
use crate::words::column::{LESS_THAN, RIGHT_KEY_BIT};
use crate::words::{LaneBlock, LaneWitness};
use jolt_field::F128;
use rand::{Rng, RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

const ZERO: F128 = F128::from_raw(0);

fn random_witness(rng: &mut ChaCha8Rng) -> LaneWitness {
    let mut words = [0; 7];
    for word in &mut words {
        *word = rng.next_u64();
    }
    words[0] &= LaneWitness::SMALL_MASK;
    LaneWitness(words)
}

/// A witness on which the relation holds: random rail words with
/// `LaneC = LaneA & LaneB`, zero residuals and control, and
/// `LessThan = LaneA[0]·RightKeyBit`.
fn satisfying_witness(rng: &mut ChaCha8Rng) -> LaneWitness {
    let lane_a = rng.next_u64();
    let lane_b = rng.next_u64();
    let right_key_bit = rng.gen::<bool>();
    let less_than = right_key_bit && lane_a & 1 == 1;
    LaneWitness([
        (u64::from(right_key_bit) << RIGHT_KEY_BIT) | (u64::from(less_than) << LESS_THAN),
        lane_a,
        lane_b,
        lane_a & lane_b,
        0,
        0,
        0,
    ])
}

// keep: (c) lane coefficient powers against the monomial identity
#[test]
fn theta_powers_are_monomials() {
    let theta = F128::from_raw(2);
    let mut power = F128::from_raw(1);
    for k in 0..128 {
        assert_eq!(theta_power(k), power, "θ^{k}");
        power *= theta;
    }
    assert_eq!(theta_power(128), ZERO);
}

// keep: (d) virtual lane columns match the protocol routing
#[test]
fn routed_columns_are_the_virtual_set() {
    let expected: Vec<usize> = (0..13).chain(64..LaneWitness::COLUMNS).collect();
    assert_eq!(routed_columns().collect::<Vec<_>>(), expected);
    assert_eq!(expected.len(), 397);
    for column in LaneWitness::COLUMNS..LaneWitness::COLUMNS + 128 {
        assert_eq!(lane_entry(column), None);
    }
    assert_eq!(
        lane_entry(12),
        Some(LaneEntry {
            form: LaneForm::B,
            row: 0,
            component: 4
        })
    );
    for column in 0..12 {
        assert_eq!(
            lane_entry(column),
            Some(LaneEntry {
                form: LaneForm::C,
                row: column as u8,
                component: 4
            })
        );
    }
    for (block, form, component) in [
        (LaneBlock::LaneA, LaneForm::A, 0),
        (LaneBlock::LaneB, LaneForm::B, 0),
        (LaneBlock::LaneC, LaneForm::C, 0),
        (LaneBlock::RdResidual, LaneForm::C, 1),
        (LaneBlock::RamResidual, LaneForm::C, 2),
        (LaneBlock::NextPCResidual, LaneForm::C, 3),
    ] {
        for row in 0..64 {
            assert_eq!(LaneBlock::of_column(block.start() + row), Some(block));
            assert_eq!(
                lane_entry(block.start() + row),
                Some(LaneEntry {
                    form,
                    row: row as u8,
                    component
                })
            );
        }
    }
}

/// `Σ_c θ^component·Z[c]` over the routed columns entering each form at each
/// row reconstructs `LaneValues::row`: the router weights of PR 2 see the same
/// relation as the row check.
// keep: (c) lane form entries reconstruct the packed forms
#[test]
fn lane_entries_reconstruct_the_forms() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x6c61_6e65);
    for _ in 0..256 {
        let z = random_witness(&mut rng);
        let mut forms = [[ZERO; 3]; LANE_ROWS];
        for column in routed_columns() {
            let entry = lane_entry(column).unwrap();
            if z.bit(column).unwrap() {
                let slot = &mut forms[usize::from(entry.row)][entry.form as usize];
                *slot += theta_power(u32::from(entry.component));
            }
        }
        // Unrouted columns of `Small` are zero by construction.
        assert_eq!(z.block(LaneBlock::Small) & !LaneWitness::SMALL_MASK, 0);
        let values = z.lane_values();
        for (row, form) in forms.iter().enumerate() {
            assert_eq!(values.row(row).unwrap(), *form, "row {row}");
        }
        assert_eq!(values.row(LANE_ROWS), None);
    }
}

/// The bitsliced residual is the field `A·B′ + C″` row by row, including for
/// `A` with every component set (no `θ`-degree overflow up to `θ⁸`).
// keep: (c) lane residuals against direct field arithmetic
#[test]
fn residual_matches_field_arithmetic() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x0e5e_0001);
    for case in 0..10_000 {
        let mut values = LaneValues::default();
        for k in 0..LANE_COMPONENTS {
            values.b[k] = rng.next_u64();
            values.c[k] = rng.next_u64();
            if case % 2 == 0 || k == 0 {
                values.a[k] = rng.next_u64();
            }
        }
        let residual = values.residual();
        let mut failing = 0;
        for row in 0..LANE_ROWS {
            let [a, b, c] = values.row(row).unwrap();
            let e = a * b + c;
            let packed = residual.iter().enumerate().fold(0_u128, |raw, (k, &w)| {
                raw | (u128::from((w >> row) & 1) << k)
            });
            assert_eq!(e, F128::from_raw(packed), "case {case} row {row}");
            failing |= u64::from(e != ZERO) << row;
        }
        assert_eq!(values.failing_rows(), failing);
        assert_eq!(values.holds(), failing == 0);
        if case % 2 == 1 {
            assert!(residual[LANE_COMPONENTS..].iter().all(|&e| e == 0));
        }
    }
}

/// On bit inputs, `E = 0` exactly when the rail holds, the residual
/// and control bits are zero and `LaneA[0]·RightKeyBit = LessThan`. A single
/// flip changes `E` at the routed row unless it changes a factor of
/// the product whose partner is zero.
// keep: (e) lane rows detect single-bit mutations with nonzero partners
#[test]
fn every_single_flip_is_detected_unless_its_partner_is_zero() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x0f11_9000);
    for _ in 0..64 {
        let z = satisfying_witness(&mut rng);
        assert!(z.lane_values().holds());
        assert_eq!(z.lane_source_violations() & 1, 0);
        let lane_a = z.block(LaneBlock::LaneA);
        for column in routed_columns() {
            let entry = lane_entry(column).unwrap();
            let row = usize::from(entry.row);
            let mut flipped = z;
            flipped.0[column / 64] ^= 1 << (column % 64);
            let partner = z.lane_values().row(row).unwrap();
            let detected = match entry.form {
                LaneForm::A => partner[1] != ZERO,
                LaneForm::B => (lane_a >> row) & 1 == 1,
                LaneForm::C => true,
            };
            assert_eq!(
                !flipped.lane_values().holds(),
                detected,
                "column {column} {entry:?}"
            );
            if detected {
                assert_eq!(
                    flipped.lane_values().failing_rows(),
                    1 << row,
                    "column {column}"
                );
            }
        }
    }
}

// keep: (e) lane checker reports the earliest invalid coordinate
#[test]
fn check_lane_reports_the_lowest_component_then_row() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x00c4_ec4e);
    let z = satisfying_witness(&mut rng);
    assert_eq!(z.lane_values().check(), Ok(()));
    assert_eq!(z.lane_values().failing_rows(), 0);
    let mut bad = z;
    bad.0[LaneBlock::NextPCResidual.index()] |= 1 << 9;
    bad.0[LaneBlock::RdResidual.index()] |= 1 << 40;
    bad.0[0] |= 1 << 5;
    assert_eq!(
        bad.lane_values().check(),
        Err(LaneFailure {
            row: 40,
            component: 1
        })
    );
    assert_eq!(
        bad.lane_values().failing_rows(),
        (1 << 9) | (1 << 40) | (1 << 5)
    );
    let mut control = z;
    control.0[0] |= 1 << 11;
    assert_eq!(
        control.lane_values().check(),
        Err(LaneFailure {
            row: 11,
            component: 4
        })
    );
    let mut less_than = z;
    less_than.0[0] ^= 1 << LESS_THAN;
    assert_eq!(
        less_than.lane_values().check(),
        Err(LaneFailure {
            row: 0,
            component: 4
        })
    );
}

/// The `θ⁴` row-0 contract `RightKeyBit·(A[i] + A[0]) = 0` reports every
/// row where `LaneA` departs from its row-0 value, and only under
/// `RightKeyBit`.
// keep: (e) lane checker rejects invalid source words
#[test]
fn lane_source_contract_violations_are_detected() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x5e0e_ce00);
    for _ in 0..1000 {
        let mut z = random_witness(&mut rng);
        let lane_a = z.block(LaneBlock::LaneA);
        let broadcast = 0_u64.wrapping_sub(lane_a & 1);
        let expected = if z.right_key_bit() {
            lane_a ^ broadcast
        } else {
            0
        };
        assert_eq!(z.lane_source_violations(), expected);
        z.0[LaneBlock::LaneA.index()] = broadcast;
        assert_eq!(z.lane_source_violations(), 0);
        if z.right_key_bit() {
            let row = rng.gen_range(1..64);
            z.0[LaneBlock::LaneA.index()] ^= 1 << row;
            assert_eq!(z.lane_source_violations(), 1 << row);
        }
    }
}

// keep: (c) guarded 2-AND regular check matches full 5x5 convolution and rejects every violation
#[test]
fn guarded_regular_check_matches_full_convolution() {
    let reference = |v: &LaneValues| {
        let right_key_bit = v.b[4] & 1 == 1;
        v.a[1..].iter().all(|&w| w == 0)
            && v.b[1..4].iter().all(|&w| w == 0)
            && v.b[4] >> 1 == 0
            && v.c[1..4].iter().all(|&w| w == 0)
            && v.c[4] >> 1 == 0
            && (!right_key_bit || v.a[0] == 0 || v.a[0] == u64::MAX)
            && v.residual().iter().all(|&w| w == 0)
    };
    let mut rng = ChaCha8Rng::seed_from_u64(0x2a4d_0001);
    for _ in 0..256 {
        let mut z = satisfying_witness(&mut rng);
        if z.right_key_bit() {
            let a = 0_u64.wrapping_sub(z.block(LaneBlock::LaneA) & 1);
            z.0[LaneBlock::LaneA.index()] = a;
            z.0[LaneBlock::LaneC.index()] = a & z.block(LaneBlock::LaneB);
        }
        let base = z.lane_values();
        assert!(base.is_regular());
        assert_eq!(base.is_regular(), reference(&base));
        assert_eq!(base.holds(), base.failing_rows() == 0);
        for field in 0..15 {
            let mut bad = base;
            let bit = 1_u64 << rng.gen_range(0..64);
            match field {
                0..5 => bad.a[field] ^= bit,
                5..10 => bad.b[field - 5] ^= bit,
                _ => bad.c[field - 10] ^= bit,
            }
            assert_eq!(bad.is_regular(), reference(&bad));
            assert_eq!(bad.holds(), bad.failing_rows() == 0);
        }
    }
}
