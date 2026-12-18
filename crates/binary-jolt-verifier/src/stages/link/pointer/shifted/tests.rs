#![expect(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    reason = "the tests construct and check the pointer and equality table dimensions"
)]

use super::{
    shifted_digit, shifted_offset_dot, AuxRead, PointerError, PointerFactor, PointerLayout,
};
use crate::points::{eq_index, equality_table};
use crate::stages::link::pointer::port::ShiftedPointer;
use crate::stages::link::pointer::{MirrorCertificate, MirrorCoefficients};
use jolt_field::{One, Zero, F128};

fn random_fields(mut state: u128) -> impl Iterator<Item = F128> {
    std::iter::from_fn(move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        Some(F128::from_raw(state))
    })
}

fn boolean_point(bits: usize, index: usize) -> Vec<F128> {
    (0..bits)
        .map(|bit| F128::from_raw(((index >> bit) & 1) as u128))
        .collect()
}

// keep: (c) certified shifted pointers match integer addition and report overflow
#[test]
fn shifted_pointer_matches_integer_addition_on_certified_rows() {
    let mut random = random_fields(0x1fc9_7a5d);
    let opened = |reads: &[AuxRead], aux: &[F128]| {
        reads
            .iter()
            .map(|read| read.evaluate(aux).unwrap())
            .collect::<Vec<_>>()
    };
    for width in 3..=5 {
        let layout = PointerLayout::affine(3 * width, 3).unwrap();
        let radix = 1 << width;
        let limit = 1 << layout.bits();
        let point = random.by_ref().take(layout.bits()).collect::<Vec<_>>();
        for word_count in 1_usize..=32 {
            let offset = word_count - 1;
            let lane = boolean_point(word_count.next_power_of_two().ilog2() as usize, offset);
            let shifted = ShiftedPointer::new(&layout, &point, &lane, word_count).unwrap();
            for prefix in [0, radix * (radix - 1), limit - radix] {
                for digit in 0..radix {
                    let base = prefix + digit;
                    let sum = base + offset;
                    let aux = layout.encode(base).unwrap();
                    let expected = if sum < limit {
                        eq_index(&point, sum).unwrap()
                    } else {
                        F128::zero()
                    };
                    let result = shifted
                        .evaluate(
                            &opened(shifted.head.reads(), &aux),
                            &opened(shifted.last_word_overflow.reads(), &aux),
                        )
                        .unwrap();
                    assert_eq!(
                        result.equality, expected,
                        "width={width}, base={base}, words={word_count}"
                    );
                    assert_eq!(
                        result.last_word_overflow,
                        if sum < limit {
                            F128::zero()
                        } else {
                            F128::one()
                        },
                        "width={width}, base={base}, words={word_count}"
                    );
                }
            }
        }

        let base = limit - 2;
        let point = boolean_point(layout.bits(), base);
        let lane = boolean_point(2, 0);
        let shifted = ShiftedPointer::new(&layout, &point, &lane, 3).unwrap();
        let aux = layout.encode(base).unwrap();
        let result = shifted
            .evaluate(
                &opened(shifted.head.reads(), &aux),
                &opened(shifted.last_word_overflow.reads(), &aux),
            )
            .unwrap();
        assert_eq!(result.equality, F128::one());
        assert_eq!(result.last_word_overflow, F128::one());
    }
}

// keep: (c) the shifted head equals the dense sum over digits and lanes at field points
#[test]
fn shifted_pointer_matches_dense_sum_on_arbitrary_indicators() {
    let mut random = random_fields(0xb83f_492e);
    for width in 3..=5 {
        let bits = 3 * width;
        let radix = 1 << width;
        let limit = 1 << bits;
        for layout in [
            PointerLayout::affine(bits, 3).unwrap(),
            PointerLayout::balanced(bits, 3).unwrap(),
        ] {
            let aux = random
                .by_ref()
                .take(layout.aux_columns())
                .collect::<Vec<_>>();
            let digits = layout
                .chunks()
                .iter()
                .map(|chunk| {
                    let mut values = aux[chunk.columns.clone()].to_vec();
                    if layout.is_affine() {
                        values.insert(0, F128::one() + values.iter().copied().sum::<F128>());
                    }
                    values
                })
                .collect::<Vec<_>>();
            let base_weights = (0..limit)
                .map(|base| {
                    digits
                        .iter()
                        .enumerate()
                        .map(|(chunk, values)| values[(base >> (chunk * width)) % radix])
                        .product::<F128>()
                })
                .collect::<Vec<_>>();
            for point in [
                random.by_ref().take(bits).collect::<Vec<_>>(),
                boolean_point(bits, limit - 3),
            ] {
                let equality = equality_table(&point).unwrap();
                let sums = (0..32)
                    .map(|offset| {
                        base_weights
                            .iter()
                            .zip(&equality[offset..])
                            .map(|(&weight, &eq)| weight * eq)
                            .sum::<F128>()
                    })
                    .collect::<Vec<_>>();
                for word_count in 1_usize..=32 {
                    let lane = random
                        .by_ref()
                        .take(word_count.next_power_of_two().ilog2() as usize)
                        .collect::<Vec<_>>();
                    let shifted = ShiftedPointer::new(&layout, &point, &lane, word_count).unwrap();
                    let expected = equality_table(&lane)
                        .unwrap()
                        .into_iter()
                        .zip(&sums)
                        .map(|(weight, &sum)| weight * sum)
                        .sum::<F128>();
                    if word_count == 32 {
                        let values = shifted
                            .head
                            .reads()
                            .iter()
                            .map(|read| read.evaluate(&aux).unwrap())
                            .collect::<Vec<_>>();
                        let polynomial = shifted
                            .head
                            .products()
                            .iter()
                            .map(|path| path.iter().map(|&index| values[index]).product::<F128>())
                            .sum::<F128>();
                        assert_eq!(polynomial, expected);
                    }
                    assert_eq!(
                        shifted.head.evaluate_aux(&aux).unwrap(),
                        expected,
                        "width={width}, affine={}, words={word_count}",
                        layout.is_affine()
                    );
                }
            }
        }
    }
}

// keep: (e) the affine certificate detects an unused nonzero base across several lane-bearing chunks
#[test]
fn shifted_certificate_checks_each_lane_bearing_digit() {
    let layout = PointerLayout::affine_digits([3, 4, 5].into_iter()).unwrap();
    let mut random = random_fields(0x79bf_123e);
    let point = random.by_ref().take(layout.bits()).collect::<Vec<_>>();
    let lane = random.by_ref().take(5).collect::<Vec<_>>();
    let port = ShiftedPointer::new(&layout, &point, &lane, 13).unwrap();
    let coefficients = layout
        .chunks()
        .iter()
        .map(|_| MirrorCoefficients {
            mirror: Some(random.next().unwrap()),
            padding: random.next().unwrap(),
        })
        .collect();
    let certificate = MirrorCertificate::new(&layout, &port.head, &point, coefficients).unwrap();
    for base in [0, 7, 127, 4095] {
        let aux = layout.encode(base).unwrap();
        assert_eq!(
            certificate.evaluate_aux(&aux, F128::one()).unwrap(),
            F128::zero()
        );
        assert_eq!(
            certificate
                .evaluate_aux(&aux, F128::zero())
                .unwrap()
                .is_zero(),
            base == 0
        );
    }
}

// keep: (e) rebinding rejects a factor whose certificate reads would use different columns
#[test]
fn shifted_certificate_rebind_preserves_read_columns() {
    let layout = PointerLayout::affine_digits([2, 3].into_iter()).unwrap();
    let mut random = random_fields(0x19fd);
    let point: Vec<_> = random.by_ref().take(layout.bits()).collect();
    let lane: Vec<_> = random.take(layout.bits()).collect();
    let factor = PointerFactor::two_slot(&layout, &point, F128::zero()).unwrap();
    let coefficients = vec![
        MirrorCoefficients {
            mirror: Some(F128::one()),
            padding: F128::one()
        };
        2
    ];
    let mut certificate = MirrorCertificate::new(&layout, &factor, &point, coefficients).unwrap();
    let unshifted = PointerFactor::one_slot(&layout, &point).unwrap();
    assert_eq!(
        certificate.rebind_factor(&unshifted),
        Err(PointerError::Dimension {
            expected: factor.reads().len(),
            actual: unshifted.reads().len(),
        })
    );
    for width in 1..=lane.len() {
        let replacement = PointerFactor::compile(&layout, &point, &lane[..width]).unwrap();
        // Widths above 2 change the second digit's direct alias without changing the read count.
        assert_eq!(
            certificate.rebind_factor(&replacement).is_ok(),
            (1..=2).contains(&width)
        );
    }
}

// keep: (c) carry-restricted digit coefficients agree with integer quotient and remainder
#[test]
fn shifted_digit_matches_division_on_every_small_input() {
    let mut random = random_fields(0x05ee_dd17);
    for radix in 1_usize..=9 {
        let eq: Vec<F128> = (&mut random).take(radix).collect();
        let offsets: Vec<F128> = (&mut random).take(radix).collect();
        for digit in 0..radix + 2 {
            for shift in (0..3 * radix + 2).chain([usize::MAX - radix, usize::MAX]) {
                for outgoing in [0, 1, 2, 3, usize::MAX / radix, usize::MAX] {
                    let carry_base = (outgoing as u128) * (radix as u128);
                    let coefficient = |offset: usize| {
                        let sum = digit as u128 + shift as u128 + offset as u128;
                        if digit < radix && sum / radix as u128 == outgoing as u128 {
                            eq[usize::try_from(sum % radix as u128).unwrap()]
                        } else {
                            F128::zero()
                        }
                    };
                    let Ok(carry_base) = usize::try_from(carry_base) else {
                        assert_eq!(shifted_digit(&eq, digit, shift, outgoing), F128::zero());
                        continue;
                    };
                    assert_eq!(shifted_digit(&eq, digit, shift, outgoing), coefficient(0));
                    for len in [0, 1, radix / 2, radix] {
                        let offsets = &offsets[..len];
                        let expected = offsets
                            .iter()
                            .enumerate()
                            .map(|(offset, &weight)| weight * coefficient(offset))
                            .sum::<F128>();
                        assert_eq!(
                            shifted_offset_dot(&eq, offsets, digit, shift, carry_base),
                            expected,
                            "radix {radix}, digit {digit}, shift {shift}, outgoing {outgoing}, offsets {len}"
                        );
                    }
                }
            }
        }
    }
}
