#![expect(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    reason = "test geometry fixes the bit and column ranges"
)]

use super::{PointerError, PointerLayout, PointerScalar};
use crate::points::eq_index;
use binary_jolt_arith::{Layout, WORD_BYTES};
use jolt_field::{One, Zero, F128};

pub(in super::super) fn evaluate(
    scalar: &PointerScalar,
    values: &[F128],
    high: F128,
    high_delta: F128,
) -> Result<F128, PointerError> {
    if values.len() != scalar.reads().len() {
        return Err(PointerError::Dimension {
            expected: scalar.reads().len(),
            actual: values.len(),
        });
    }
    let value = |index: Option<usize>| {
        index
            .and_then(|index| values.get(index))
            .copied()
            .unwrap_or_default()
    };
    let mut carry = F128::zero();
    let mut word = high;
    for digit in scalar.digits() {
        word += value(digit.word) + value(digit.word_delta) * carry;
        carry = value(digit.generate) + value(digit.propagate) * carry;
    }
    Ok(word + high_delta * carry)
}

fn evaluate_reads(scalar: &PointerScalar, aux: &[F128], high: F128, high_delta: F128) -> F128 {
    let values = scalar
        .reads()
        .iter()
        .map(|read| read.evaluate(aux).unwrap())
        .collect::<Vec<_>>();
    evaluate(scalar, &values, high, high_delta).unwrap()
}

fn lift(word: u64, weights: &[F128; 64]) -> F128 {
    weights
        .iter()
        .enumerate()
        .filter_map(|(bit, &weight)| (word >> bit & 1 != 0).then_some(weight))
        .sum()
}

fn address_high(ram: &Layout, weights: &[F128; 64]) -> (F128, F128) {
    let span = WORD_BYTES << ram.log_K_ram();
    let address = ram.lowest_address();
    let high_word = address & !(span - 1);
    let high = lift(high_word, weights);
    let high_delta = if address & (span - 1) == 0 {
        F128::zero()
    } else {
        lift(high_word.checked_add(span).unwrap(), weights) + high
    };
    (high, high_delta)
}

// keep: (c) byte addresses and the last-word bound agree with integer addition
#[test]
fn scalar_pointer_reads_match_integer_addition() {
    let point = core::array::from_fn::<_, 6, _>(|i| F128::from_raw(0x149a_72ab << (8 * i)));
    let weights = core::array::from_fn(|i| eq_index(&point, i).unwrap());
    for width in 3..=5 {
        let bits = 3 * width;
        let limit = 1_usize << bits;
        let byte_span = WORD_BYTES * limit as u64;
        for layout in [
            PointerLayout::balanced(bits, 3).unwrap(),
            PointerLayout::affine(bits, 3).unwrap(),
        ] {
            for lowest_address in [
                0x7fff_8000,
                byte_span - WORD_BYTES,
                u64::MAX - byte_span + 1,
            ] {
                let ram = Layout::new(1, bits, lowest_address).unwrap();
                let address = PointerScalar::byte_address(&layout, &ram, &point).unwrap();
                let (high, high_delta) = address_high(&ram, &weights);
                for pointer in [0, 1, (1 << width) - 1, (1 << (width * 2)) - 1, limit - 1] {
                    let expected = lowest_address + WORD_BYTES * pointer as u64;
                    assert_eq!(
                        evaluate_reads(
                            &address,
                            &layout.encode(pointer).unwrap(),
                            high,
                            high_delta
                        ),
                        lift(expected, &weights)
                    );
                }
            }
            for length in 1..=32 {
                let bound = PointerScalar::bounds(&layout, length - 1).unwrap();
                let last_legal = limit - length;
                let aux = layout.encode(last_legal).unwrap();
                assert_eq!(
                    evaluate_reads(&bound, &aux, F128::zero(), F128::one()),
                    F128::zero()
                );
                if length > 1 {
                    let aux = layout.encode(last_legal + 1).unwrap();
                    assert_eq!(
                        evaluate_reads(&bound, &aux, F128::zero(), F128::one()),
                        F128::one()
                    );
                } else {
                    assert!(bound.reads().is_empty());
                }
            }
        }
    }
}

// keep: (c) affine scalar polynomials agree with the direct sum over digit tuples
#[test]
fn scalar_pointer_reads_at_arbitrary_field_indicators() {
    let mut seed = 0xc838_6ae5_5c73_1177_8a00_4333_bbc9_5901;
    let mut random_field = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        F128::from_raw(seed)
    };
    for width in 3..=5 {
        let bits = 2 * width;
        let limit = 1_usize << bits;
        let lowest_address = WORD_BYTES * (limit as u64 - 1);
        let ram = Layout::new(1, bits, lowest_address).unwrap();
        let layout = PointerLayout::affine(bits, 2).unwrap();
        for _ in 0..4 {
            let point = core::array::from_fn::<_, 6, _>(|_| random_field());
            let weights = core::array::from_fn(|i| eq_index(&point, i).unwrap());
            let address = PointerScalar::byte_address(&layout, &ram, &point).unwrap();
            let (high, high_delta) = address_high(&ram, &weights);
            let bound = PointerScalar::bounds(&layout, 31).unwrap();
            let mut aux = vec![F128::zero(); layout.aux_columns()];
            let indicators = layout
                .chunks()
                .iter()
                .map(|chunk| {
                    let committed = &mut aux[chunk.columns.clone()];
                    committed.fill_with(&mut random_field);
                    let zero = F128::one() + committed.iter().sum::<F128>();
                    core::iter::once(zero)
                        .chain(committed.iter().copied())
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let (mut address_sum, mut overflow_sum) = (F128::zero(), F128::zero());
            for (high, &high_weight) in indicators[1].iter().enumerate() {
                for (low, &low_weight) in indicators[0].iter().enumerate() {
                    let pointer = (high << width) | low;
                    let weight = low_weight * high_weight;
                    address_sum +=
                        weight * lift(lowest_address + WORD_BYTES * pointer as u64, &weights);
                    if pointer + 31 >= limit {
                        overflow_sum += weight;
                    }
                }
            }
            assert_eq!(
                evaluate_reads(&address, &aux, high, high_delta),
                address_sum
            );
            assert_eq!(
                evaluate_reads(&bound, &aux, F128::zero(), F128::one()),
                overflow_sum
            );
        }
    }
}
