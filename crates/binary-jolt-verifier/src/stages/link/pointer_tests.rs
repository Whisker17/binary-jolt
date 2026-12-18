#![expect(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    reason = "test fixtures have fixed checked geometry"
)]

use super::super::affine::AffinePointer;
use super::super::record::RecordCheck;
use super::{MirrorCertificate, MirrorCoefficients, PointerChunk, PointerFactor, PointerLayout};
use crate::points;
use jolt_field::{One, Zero, F128};

fn point(bits: usize) -> Vec<F128> {
    (0..bits)
        .map(|bit| F128::from_raw(0x0123_4567_89ab_cdef * (bit as u128 + 1)))
        .collect()
}

fn coefficients(layout: &PointerLayout) -> Vec<MirrorCoefficients> {
    (0..layout.chunks().len())
        .map(|chunk| MirrorCoefficients {
            mirror: layout
                .needs_mirror(&layout.chunks()[chunk])
                .then(|| F128::from_raw(1 << (100 + chunk))),
            padding: F128::from_raw(1 << chunk),
        })
        .collect()
}

/// The certificate of a one-slot pointer at `point`, or of a two-slot one at slot 0.
fn certificate(layout: &PointerLayout, point: &[F128], two_slot: bool) -> MirrorCertificate {
    let factor = if two_slot {
        PointerFactor::two_slot(layout, point, F128::zero()).unwrap()
    } else {
        PointerFactor::one_slot(layout, point).unwrap()
    };
    MirrorCertificate::new(layout, &factor, point, coefficients(layout)).unwrap()
}

fn make_certificate(layout: &PointerLayout) -> MirrorCertificate {
    certificate(layout, &point(layout.bits()), false)
}

// keep: (e) An exempt digit still has to be zero on dead records.
#[test]
fn mixed_pointer_checks_padding_and_certified_digits() {
    let layout = PointerLayout::affine_digits([1, 2].into_iter()).unwrap();
    let draws = point(3);
    let coefficients = MirrorCoefficients::split(&layout, &draws).unwrap();
    assert_eq!(coefficients[0].mirror, None);
    assert_eq!(coefficients[0].padding, draws[0]);
    assert_eq!(coefficients[1].mirror, Some(draws[1]));
    assert!(MirrorCoefficients::split(&layout, &draws[..2]).is_err());
    assert!(MirrorCoefficients::split(&layout, &point(4)).is_err());
    let factor = PointerFactor::one_slot(&layout, &draws).unwrap();
    let cert = MirrorCertificate::new(&layout, &factor, &draws, coefficients).unwrap();
    assert_eq!((cert.factor_reads(), cert.reads().len()), (2, 2));
    let member = RecordCheck::one_hot(layout.bits(), &cert).unwrap();
    let evaluate = |aux: &[F128], used| {
        let mut values = vec![F128::one()];
        values.extend(
            factor
                .reads()
                .iter()
                .chain(cert.reads())
                .map(|r| r.evaluate(aux).unwrap()),
        );
        values.push(used);
        let residual = member.evaluate(&values).unwrap();
        assert_eq!(residual, cert.evaluate_aux(aux, used).unwrap());
        residual
    };
    let mut aux = layout.encode(1).unwrap();
    assert_eq!(evaluate(&aux, F128::zero()), draws[0]);
    assert_eq!(evaluate(&aux, F128::one()), F128::zero());
    let start = layout.chunks()[1].columns.start;
    aux[start..start + 2].fill(F128::one());
    assert_ne!(evaluate(&aux, F128::one()), F128::zero());
}

// keep: (e) both affine endpoints require the same layout-dependent mirror mask.
#[test]
fn affine_rejects_missing_and_extra_mirrors() {
    let pointer = AffinePointer::new(vec![1, 2]).unwrap();
    for mirror in [None, Some(F128::one())] {
        let coefficients = [MirrorCoefficients {
            mirror,
            padding: F128::one(),
        }; 2];
        assert!(pointer.mirror(&point(3), &coefficients).is_err());
        assert!(pointer.mirror_constant(&point(3), &coefficients).is_err());
    }
}

// keep: (c) a stored one-bit digit commits two independent indicators.
#[test]
fn stored_one_bit_requires_both_draws() {
    let layout = PointerLayout::balanced(1, 1).unwrap();
    assert_eq!(MirrorCoefficients::draws(&layout), 2);
    let cert = make_certificate(&layout);
    let mut aux = layout.encode(0).unwrap();
    for bit in [F128::zero(), F128::one()] {
        aux[layout.chunks()[0].columns.clone()].fill(bit);
        assert_ne!(cert.evaluate_aux(&aux, F128::one()).unwrap(), F128::zero());
    }
}

// keep: (d) auxiliary pointer coordinates match literal vectors
#[test]
fn binary_field_aux_layout_matches_spec_vectors() {
    for (bits, widths, offsets, exponent) in [
        (1, vec![1], vec![4], 3),
        (2, vec![2], vec![4], 3),
        (3, vec![3], vec![8], 4),
        (5, vec![5], vec![32], 6),
        (10, vec![5, 5], vec![32, 64], 7),
        (22, vec![5, 5, 4, 4, 4], vec![32, 64, 16, 96, 112], 7),
        (
            32,
            vec![5, 5, 5, 5, 4, 4, 4],
            vec![32, 64, 96, 128, 16, 160, 176],
            8,
        ),
    ] {
        let layout = PointerLayout::new(bits).unwrap();
        assert_eq!(layout.aux_exponent(), exponent);
        assert_eq!(
            layout
                .chunks()
                .iter()
                .map(|chunk| chunk.bits.len())
                .collect::<Vec<_>>(),
            widths
        );
        assert_eq!(
            layout
                .chunks()
                .iter()
                .map(|chunk| chunk.columns.start)
                .collect::<Vec<_>>(),
            offsets
        );
    }
}

// keep: (e) inactive pointers fail the certificate unless their pointer is zero
#[test]
fn pointer_factors_match_cycle_equality_at_slots_and_field_slot_points() {
    for bits in [1, 2, 3, 5, 22] {
        let layout = PointerLayout::new(bits).unwrap();
        let point = point(bits);
        let limit = 1_usize << bits;
        let mut pointers = if bits <= 5 {
            (0..limit).collect::<Vec<_>>()
        } else {
            vec![0, 1, limit - 2, limit - 1]
        };
        if bits == 22 {
            for chunk in layout.chunks() {
                let boundary = 1_usize << chunk.bits.end;
                for pointer in [boundary - 1, boundary, boundary + 1] {
                    if pointer < limit {
                        pointers.push(pointer);
                    }
                }
            }
            let mut random = 0x12ab_34cd_usize;
            for _ in 0..32 {
                random ^= random << 13;
                random ^= random >> 7;
                random ^= random << 17;
                pointers.push(random & (limit - 1));
            }
        }
        let one_slot = PointerFactor::one_slot(&layout, &point).unwrap();
        let certificates = [
            certificate(&layout, &point, false),
            certificate(&layout, &point, true),
        ];
        for pointer in pointers {
            let aux = layout.encode(pointer).unwrap();
            let expected_zero = points::eq_index(&point, pointer).unwrap();
            let expected_one = if pointer + 1 < limit {
                points::eq_index(&point, pointer + 1).unwrap()
            } else {
                F128::zero()
            };
            assert_eq!(one_slot.evaluate_aux(&aux).unwrap(), expected_zero);
            for cert in &certificates {
                assert_eq!(cert.evaluate_aux(&aux, F128::one()).unwrap(), F128::zero());
                assert_eq!(
                    cert.evaluate_aux(&aux, F128::zero()).unwrap() == F128::zero(),
                    pointer == 0
                );
            }
            for slot in [F128::zero(), F128::one(), F128::from_raw(0xf1ab_9e72)] {
                let pair = PointerFactor::two_slot(&layout, &point, slot).unwrap();
                let expected = (F128::one() + slot) * expected_zero + slot * expected_one;
                assert_eq!(
                    pair.evaluate_aux(&aux).unwrap(),
                    expected,
                    "t={bits}, sigma={pointer}"
                );
                let values = pair
                    .reads()
                    .iter()
                    .map(|read| read.evaluate(&aux).unwrap())
                    .collect::<Vec<_>>();
                let polynomial = pair
                    .products()
                    .iter()
                    .map(|product| product.iter().map(|index| values[*index]).product::<F128>())
                    .sum::<F128>();
                assert_eq!(polynomial, expected);
            }
        }
    }
}

// keep: (c) carry products match the dense shift over arbitrary indicators
#[test]
fn carry_product_is_dense_shift_extension_for_arbitrary_indicator_values() {
    let layout = PointerLayout::new(10).unwrap();
    let point = point(10);
    let mut aux = layout.encode(0).unwrap();
    for (chunk_index, chunk) in layout.chunks().iter().enumerate() {
        for (digit, column) in chunk.columns.clone().enumerate() {
            aux[column] = F128::from_raw((digit as u128 + 1) * (chunk_index as u128 + 7));
        }
    }
    let mut dense = [F128::zero(); 2];
    for pointer in 0..1 << 10 {
        let weight = layout
            .chunks()
            .iter()
            .map(|chunk| {
                let digit = (pointer >> chunk.bits.start) & (chunk.columns.len() - 1);
                aux[chunk.columns.start + digit]
            })
            .product::<F128>();
        dense[0] += weight * points::eq_index(&point, pointer).unwrap();
        if pointer + 1 < 1 << 10 {
            dense[1] += weight * points::eq_index(&point, pointer + 1).unwrap();
        }
    }
    let slot = F128::from_raw(0x000a_bcde);
    let pair = PointerFactor::two_slot(&layout, &point, slot).unwrap();
    assert_eq!(
        pair.evaluate_aux(&aux).unwrap(),
        (F128::one() + slot) * dense[0] + slot * dense[1]
    );
}

// keep: (e) the certificate detects non-one-hot and nonzero inactive digits
#[test]
fn certificate_rejects_every_non_onehot_small_chunk_and_dead_nonzero_digit() {
    let layout = PointerLayout::new(3).unwrap();
    let chunk = &layout.chunks()[0];
    for two_slot in [false, true] {
        let certificate = certificate(&layout, &point(3), two_slot);
        for assignment in 0_u32..256 {
            let mut aux = vec![F128::zero(); layout.aux_columns()];
            for (digit, column) in chunk.columns.clone().enumerate() {
                aux[column] = F128::from_raw(u128::from((assignment >> digit) & 1));
            }
            assert_eq!(
                certificate.evaluate_aux(&aux, F128::one()).unwrap() == F128::zero(),
                assignment.is_power_of_two(),
                "live assignment {assignment}"
            );
            assert_eq!(
                certificate.evaluate_aux(&aux, F128::zero()).unwrap() == F128::zero(),
                assignment == 1,
                "dead assignment {assignment}"
            );
        }
    }
    let layout = PointerLayout::new(22).unwrap();
    for two_slot in [false, true] {
        let certificate = certificate(&layout, &point(22), two_slot);
        for chunk in layout.chunks() {
            for set_digits in [vec![], vec![0, 1], vec![0, 1, 2]] {
                let mut aux = layout.encode(0).unwrap();
                aux[chunk.columns.clone()].fill(F128::zero());
                for digit in set_digits {
                    aux[chunk.columns.start + digit] = F128::one();
                }
                assert_ne!(
                    certificate.evaluate_aux(&aux, F128::one()).unwrap(),
                    F128::zero()
                );
            }
        }
    }
}

/// Every pointer kind: full one-slot, full two-slot (`d = 1` and `d > 1`) and
/// affine digit zero. Each rejects two hot entries in a chunk, no hot entry
/// while used, and a hot nonzero digit while unused; honest records pass.
// keep: (e) the mirror detects invalid pointers across layouts
#[test]
fn mirror_rejects_non_onehot_pointers_of_every_kind() {
    let layouts = [
        (PointerLayout::new(5).unwrap(), false),
        (PointerLayout::new(22).unwrap(), false),
        (PointerLayout::new(5).unwrap(), true),
        (PointerLayout::new(22).unwrap(), true),
        (PointerLayout::affine(12, 2).unwrap(), false),
        (PointerLayout::affine(24, 3).unwrap(), false),
    ];
    for (layout, two_slot) in layouts {
        let bits = layout.bits();
        let certificate = certificate(&layout, &point(bits), two_slot);
        let honest = (1 << bits) / 3 + 5;
        let aux = layout.encode(honest).unwrap();
        assert_eq!(
            certificate.evaluate_aux(&aux, F128::one()).unwrap(),
            F128::zero()
        );
        let dead = layout.encode(0).unwrap();
        assert_eq!(
            certificate.evaluate_aux(&dead, F128::zero()).unwrap(),
            F128::zero()
        );
        for chunk in layout.chunks() {
            let digit = (honest >> chunk.bits.start) & (layout.radix(chunk) - 1);
            assert_ne!(digit, 0);
            let stored = |digit: usize| {
                (digit >= layout.first_digit())
                    .then(|| chunk.columns.start + digit - layout.first_digit())
            };
            // Two hot entries: add a second digit next to the honest one.
            let mut two = aux.clone();
            let other = if digit == 1 { 2 } else { 1 };
            two[stored(other).unwrap()] += F128::one();
            assert_ne!(
                certificate.evaluate_aux(&two, F128::one()).unwrap(),
                F128::zero()
            );
            // None hot while used: clear the chunk. Under affine digit zero a
            // cleared chunk is digit 0, so clear the virtual digit instead by
            // setting three stored digits (full weight 3).
            let mut none = aux.clone();
            none[chunk.columns.clone()].fill(F128::zero());
            if layout.is_affine() {
                none[stored(1).unwrap()] = F128::one();
                none[stored(2).unwrap()] = F128::one();
                none[stored(3).unwrap()] = F128::one();
            }
            assert_ne!(
                certificate.evaluate_aux(&none, F128::one()).unwrap(),
                F128::zero()
            );
            // Hot while unused: a dead record pointing at a nonzero digit.
            let mut hot = dead.clone();
            if let Some(zero) = stored(0) {
                hot[zero] = F128::zero();
            }
            hot[stored(1).unwrap()] = F128::one();
            assert_ne!(
                certificate.evaluate_aux(&hot, F128::zero()).unwrap(),
                F128::zero()
            );
        }
    }
}

// keep: (d) mirror reads follow the specified pointer wire order
#[test]
fn mirror_reads_follow_the_pointer_reads_in_wire_order() {
    let layout = PointerLayout::new(22).unwrap();
    let r = point(22);
    let one = certificate(&layout, &r, false);
    let two = certificate(&layout, &r, true);
    let d = layout.chunks().len();
    assert_eq!((one.factor_reads(), one.reads().len()), (d, d + 1));
    assert_eq!((two.factor_reads(), two.reads().len()), (3 * d - 2, d + 2));
    let single = PointerLayout::new(5).unwrap();
    let pair = certificate(&single, &point(5), true);
    assert_eq!((pair.factor_reads(), pair.reads().len()), (1, 3));
    let aux = layout.encode(0x2a_5c3d).unwrap();
    let factor = PointerFactor::one_slot(&layout, &r).unwrap();
    let digits = factor
        .reads()
        .iter()
        .map(|read| read.evaluate(&aux).unwrap())
        .collect::<Vec<_>>();
    // A_0 precedes the mirrored reads of a two-slot pointer and equals D_0.
    assert_eq!(two.reads()[0].evaluate(&aux).unwrap(), digits[0]);
    for (u, chunk) in layout.chunks().iter().enumerate() {
        let digit = (0x2a_5c3d >> chunk.bits.start) & (layout.radix(chunk) - 1);
        let mirrored =
            points::eq_index(&super::mirrored_point(&r[chunk.bits.clone()]), digit).unwrap();
        assert_eq!(one.reads()[u].evaluate(&aux).unwrap(), mirrored);
        assert_eq!(two.reads()[1 + u].evaluate(&aux).unwrap(), mirrored);
    }
    let check = RecordCheck::one_hot(layout.bits(), &one).unwrap();
    let mut values = vec![F128::one()];
    values.extend(digits);
    values.extend(one.reads().iter().map(|read| read.evaluate(&aux).unwrap()));
    values.push(F128::one());
    assert_eq!(check.evaluate(&values).unwrap(), F128::zero());
    assert!(check.degrees().iter().all(|&degree| degree == 3));
}

// keep: (e) pointer APIs reject invalid dimensions and indices
#[test]
fn pointer_public_inputs_reject_wrong_dimensions_and_out_of_domain_indices() {
    assert!(PointerLayout::new(0).is_err());
    assert!(PointerLayout::new(usize::BITS as usize).is_err());
    let layout = PointerLayout::new(5).unwrap();
    assert!(layout.encode(32).is_err());
    assert!(PointerFactor::one_slot(&layout, &point(4)).is_err());
    assert!(PointerFactor::two_slot(&layout, &point(6), F128::zero()).is_err());
    let factor = PointerFactor::one_slot(&layout, &point(5)).unwrap();
    assert!(factor.evaluate(&[]).is_err());
    assert!(factor.evaluate_aux(&[]).is_err());
    let five = point(5);
    assert!(MirrorCertificate::new(&layout, &factor, &five, vec![]).is_err());
    assert!(MirrorCertificate::new(&layout, &factor, &point(4), coefficients(&layout)).is_err());
    let certificate = make_certificate(&layout);
    assert!(certificate.residual(&[], F128::one()).is_err());
}

// keep: (e) affine pointer certificates detect nonzero inactive digits
#[test]
fn affine_indicators_reconstruct_equality_carries_and_moments_at_field_points() {
    for (bits, digits) in [(1, 1), (6, 2), (12, 1), (24, 2), (32, 7)] {
        let layout = PointerLayout::affine(bits, digits).unwrap();
        let r = point(bits);
        let certificate = make_certificate(&layout);
        let limit = 1_usize << bits;
        for pointer in [0, 1, limit / 2 - 1, limit / 2, limit - 1] {
            let aux = layout.encode(pointer).unwrap();
            assert_eq!(
                aux.iter().filter(|&&bit| bit == F128::one()).count(),
                layout
                    .chunks()
                    .iter()
                    .filter(|chunk| (pointer >> chunk.bits.start) & (layout.radix(chunk) - 1) != 0)
                    .count()
            );
            assert_eq!(
                PointerFactor::one_slot(&layout, &r)
                    .unwrap()
                    .evaluate_aux(&aux)
                    .unwrap(),
                points::eq_index(&r, pointer).unwrap()
            );
            assert_eq!(
                certificate.evaluate_aux(&aux, F128::one()).unwrap(),
                F128::zero()
            );
            assert_eq!(
                certificate.evaluate_aux(&aux, F128::zero()).unwrap() == F128::zero(),
                pointer == 0
            );
            for slot in [F128::zero(), F128::one(), F128::from_raw(0x13f)] {
                let expected = (F128::one() + slot) * points::eq_index(&r, pointer).unwrap()
                    + slot
                        * if pointer + 1 < limit {
                            points::eq_index(&r, pointer + 1).unwrap()
                        } else {
                            F128::zero()
                        };
                assert_eq!(
                    PointerFactor::two_slot(&layout, &r, slot)
                        .unwrap()
                        .evaluate_aux(&aux)
                        .unwrap(),
                    expected
                );
            }
        }
    }
    let layout = PointerLayout::affine(6, 2).unwrap();
    let r = point(6);
    let mut aux = layout.encode(0).unwrap();
    for chunk in layout.chunks() {
        for (index, column) in chunk.columns.clone().enumerate() {
            aux[column] = F128::from_raw(19 + index as u128 * 31);
        }
    }
    let virtual_digit = |chunk: &PointerChunk, digit: usize| {
        if digit == 0 {
            F128::one()
                + chunk
                    .columns
                    .clone()
                    .map(|column| aux[column])
                    .sum::<F128>()
        } else {
            aux[chunk.columns.start + digit - 1]
        }
    };
    for slot in [F128::zero(), F128::one(), F128::from_raw(0xab)] {
        let expected = (0..64)
            .map(|pointer| {
                let weight = layout
                    .chunks()
                    .iter()
                    .map(|chunk| {
                        virtual_digit(
                            chunk,
                            (pointer >> chunk.bits.start) & (layout.radix(chunk) - 1),
                        )
                    })
                    .product::<F128>();
                weight
                    * ((F128::one() + slot) * points::eq_index(&r, pointer).unwrap()
                        + slot
                            * if pointer < 63 {
                                points::eq_index(&r, pointer + 1).unwrap()
                            } else {
                                F128::zero()
                            })
            })
            .sum::<F128>();
        assert_eq!(
            PointerFactor::two_slot(&layout, &r, slot)
                .unwrap()
                .evaluate_aux(&aux)
                .unwrap(),
            expected
        );
    }
    let certificate = make_certificate(&layout);
    for used in [F128::zero(), F128::one(), F128::from_raw(0xcd)] {
        let mut expected = F128::zero();
        for (chunk, beta) in layout.chunks().iter().zip(certificate.coefficients()) {
            let coordinates = &r[chunk.bits.clone()];
            let flipped = super::mirrored_point(coordinates);
            let mut reads = [F128::zero(); 2];
            for digit in 0..layout.radix(chunk) {
                let value = virtual_digit(chunk, digit);
                reads[0] += value * points::eq_index(coordinates, digit).unwrap();
                reads[1] += value * points::eq_index(&flipped, digit).unwrap();
            }
            let target = coordinates
                .iter()
                .map(|&x| x * (F128::one() + x))
                .product::<F128>();
            expected += beta.mirror.unwrap_or_default() * (reads[0] * reads[1] + target)
                + beta.padding * (virtual_digit(chunk, 0) + F128::one()) * (F128::one() + used);
        }
        assert_eq!(certificate.evaluate_aux(&aux, used).unwrap(), expected);
    }
}
