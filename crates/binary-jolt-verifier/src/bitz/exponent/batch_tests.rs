#![expect(clippy::unwrap_used, reason = "checked test geometry and field points")]

use super::{Batch, BitzError, ONE};
use crate::{
    bitz::{
        exponent::gkr::{column_grind_bits, forests},
        plan::{BitzVersion, Levels},
    },
    points::equality_table,
    transcript::BinaryJoltTranscript,
};
use jolt_field::F128;

fn interpolate(point: &[F128], values: impl IntoIterator<Item = F128>) -> F128 {
    equality_table(point)
        .unwrap()
        .into_iter()
        .zip(values)
        .map(|(weight, value)| weight * value)
        .sum()
}

fn reference_levels() -> Levels {
    Levels::checked(32, &[10, 12, 11, 10, 10], &BitzVersion::DEFAULT).unwrap()
}

// keep: (d) The reference root uses the widest column point, and empty points omit grinding.
#[test]
fn root_grinding_uses_the_maximum_column_width() {
    let levels = reference_levels();
    let batch = Batch::new(&levels);
    assert_eq!(batch.column_log(), 22);
    assert_eq!(batch.root_grind_bits::<BinaryJoltTranscript>().unwrap(), 5);
    assert_eq!(column_grind_bits::<BinaryJoltTranscript>(22).unwrap(), 5);
    assert_eq!(column_grind_bits::<BinaryJoltTranscript>(0).unwrap(), 0);

    for levels in [
        Levels::absent(),
        Levels::checked(2, &[2], &BitzVersion::DEFAULT).unwrap(),
    ] {
        let bits = Batch::new(&levels).root_grind_bits::<BinaryJoltTranscript>();
        assert_eq!(bits.unwrap(), 0);
    }
}

// keep: (d) Bottom rounds charge the cofactor degree when they also test parity.
#[test]
fn bottom_column_rounds_charge_the_cofactor_degree() {
    let levels = reference_levels();
    let bottom = Batch::new(&levels).layers().last().unwrap();
    for round in 0..bottom.parent_vars() {
        let bits = bottom.round_grind_bits::<BinaryJoltTranscript>(round);
        assert_eq!(bits.unwrap(), 2, "round {round}");
    }

    let single = Levels::checked(2, &[1], &BitzVersion::DEFAULT).unwrap();
    let left = forests(single.terminal().unwrap()).next().unwrap();
    let binary_bottom = left.layers().last().unwrap();
    assert_eq!(
        binary_bottom
            .round_grind_bits::<BinaryJoltTranscript>(0)
            .unwrap(),
        1
    );
}

// keep: (c) Root pairs match explicit slot interpolation
#[test]
fn root_pairs_and_unused_slot_match_explicit_interpolation() {
    let levels = Levels::checked(9, &[8, 8], &BitzVersion::DEFAULT).unwrap();
    let batch = Batch::new(&levels);
    let [root, terminal, low_slot, high_slot] = [5, 6, 7, 9].map(F128::from_raw);
    let slot_point = [low_slot, high_slot];
    let explicit = interpolate(&slot_point, [root, root, terminal, ONE]);
    assert_eq!(
        batch.root_claim(&slot_point, &[root], terminal).unwrap(),
        explicit
    );
}

// keep: (e) Leaf claims reject inconsistent padding masks
#[test]
fn padded_leaf_matches_explicit_cube_and_rejects_wrong_masks() {
    let levels = Levels::checked(9, &[8, 8], &BitzVersion::DEFAULT).unwrap();
    let batch = Batch::new(&levels);
    let columns = [7].map(F128::from_raw);
    let rows = [9, 10, 11, 12, 13, 14, 15, 17].map(F128::from_raw);
    let slots = [2, 3].map(F128::from_raw);
    let point = [columns.as_slice(), &rows, &slots].concat();
    let row_low = rows.first().copied().unwrap();
    let column = columns.first().copied().unwrap();
    let [two, three, four, five] = [2, 3, 4, 5].map(F128::from_raw);
    let leaves = [
        ONE + row_low * two + column * four,
        ONE + row_low * three,
        ONE + row_low * five,
    ];
    let explicit_cube = |pad_rows: bool| {
        (0..2048).map(move |vertex| {
            let c = F128::from_raw(vertex & 1);
            let low_row = F128::from_raw((vertex >> 1) & 1);
            let high_row = (vertex >> 8) & 1;
            match vertex >> 9 {
                0 => ONE + low_row * two + c * four,
                1 if !pad_rows || high_row == 0 => ONE + low_row * three,
                2 => ONE + low_row * five,
                _ => ONE,
            }
        })
    };
    let explicit_claim = interpolate(&point, explicit_cube(true));
    batch
        .check_leaf_claim(&point, &leaves, explicit_claim)
        .unwrap();
    let unmasked_claim = interpolate(&point, explicit_cube(false));
    assert!(matches!(
        batch.check_leaf_claim(&point, &leaves, unmasked_claim),
        Err(BitzError::LeafClaim)
    ));
    for index in 0..leaves.len() {
        let mut changed = leaves;
        *changed.get_mut(index).unwrap() += ONE;
        assert!(matches!(
            batch.check_leaf_claim(&point, &changed, explicit_claim),
            Err(BitzError::LeafClaim)
        ));
    }
}

// keep: (c) The compiled equations preserve parity where two levels share the same table split.
#[test]
fn combined_opened_leaves_bind_parity_at_the_shared_split() {
    use crate::bitz::exponent::{OpenedLeaves, PublicInput};
    use crate::bitz::tensor::CoefficientTensor;
    use binary_jolt_integer::Modulus;

    let levels = Levels::checked(12, &[8, 7], &BitzVersion::DEFAULT).unwrap();
    let batch = Batch::new(&levels);
    let zero = F128::from_raw(0);
    let generator = F128::from_raw(2);
    let coefficients = [2, 4, 8, 16, 32].map(F128::from_raw);
    let modulus = Modulus::new((1 << 64) + 13).unwrap();
    modulus.with_proof_prime(|prime| {
        let tensor = CoefficientTensor::new(vec![[prime.one(), prime.zero()]; 12]);
        let input = PublicInput {
            prime,
            tensor: &tensor,
            target: prime.one(),
            levels: &levels,
        };
        let opened = OpenedLeaves {
            point: vec![zero; batch.column_log() + batch.row_log() + batch.slot_log()],
            values: vec![generator; 3],
            tensors: input.level_tensors().unwrap(),
        };
        let mut partials = [0; 16];
        *partials.first_mut().unwrap() = 1;
        let (terms, target) = batch
            .combine_opened(&input, &opened, &partials, coefficients.to_vec())
            .unwrap();

        // Each of the two bit tables has one set bit at (row 0, column 0).
        let [left, right, first_parity, next, last_parity] = coefficients;
        let left_value = left * (generator + ONE) + first_parity;
        let right_value = (right + next) * (generator + ONE) + first_parity + last_parity;
        let [left_leaf, right_leaf, next_left_leaf]: &[_; 3] = terms.as_slice().try_into().unwrap();
        assert_eq!(left_leaf.rows.first(), Some(&left_value));
        assert_eq!(right_leaf.table, next_left_leaf.table);
        assert_eq!(right_leaf.columns, next_left_leaf.columns);
        assert_eq!(right_leaf.rows.len(), next_left_leaf.rows.len());
        assert_eq!(
            *right_leaf.rows.first().unwrap() + *next_left_leaf.rows.first().unwrap(),
            right_value
        );
        assert_eq!(target, left_value + right_value);

        *partials.first_mut().unwrap() = 0;
        let (_, changed) = batch
            .combine_opened(&input, &opened, &partials, coefficients.to_vec())
            .unwrap();
        assert_eq!(changed + last_parity, target);
    });
}
