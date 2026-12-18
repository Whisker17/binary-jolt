//! The residual bound `D`: every Boolean logical assignment, honest
//! or not, has `|Delta| < 2^D`, and some corner assignment needs all `D`
//! bits.
//!
//! Assignments here are logical bit vectors, one value per view, so they
//! include the ones no record produces (an inconsistent packed decoder, a
//! complement view whose sign disagrees with its word).

use proptest::arbitrary::any;
use proptest::array::uniform6;
use proptest::test_runner::{TestCaseError, TestRunner};

use super::*;

/// Every equation's residual on raw view values, over the integers.
fn residuals(class: &IntegerClass, values: &[u64]) -> Vec<BigInt> {
    class
        .equations()
        .iter()
        .map(|equation| equation.compile::<BigInt>().residual(values).unwrap())
        .collect()
}

/// The view values of `words`, each truncated to its view's width.
fn assignment(class: &IntegerClass, words: &[u64]) -> Vec<u64> {
    let w = class.width();
    class
        .views()
        .iter()
        .zip(words)
        .map(|(view, &word)| word & width(view.kind.width(w)).mask())
        .collect()
}

/// Fails the property case when a residual reaches `2^D`.
fn below_bound(op: MOpcode, residuals: Vec<BigInt>) -> Result<(), TestCaseError> {
    let bound = op.class().residual_bits();
    match residuals
        .into_iter()
        .find(|residual| residual.bits() > bound)
    {
        Some(residual) => Err(TestCaseError::fail(format!("{op:?}: {residual}"))),
        None => Ok(()),
    }
}

// keep: (c) integer residual bounds for arbitrary logical inputs
#[test]
fn random_logical_assignments_stay_below_the_bound() {
    let strategy = (0..MOpcode::ALL.len(), uniform6(any::<u64>()));
    TestRunner::default()
        .run(&strategy, |(index, words)| {
            let op = MOpcode::ALL[index];
            let class = op.class();
            below_bound(op, residuals(class, &assignment(class, &words)))
        })
        .unwrap();
}

// keep: (c) integer residual bounds for packed records
#[test]
fn random_records_stay_below_the_bound() {
    let strategy = (
        0..MOpcode::ALL.len(),
        uniform6(any::<u64>()),
        0u8..64,
        any::<[bool; 3]>(),
    );
    TestRunner::default()
        .run(&strategy, |(index, words, position, flags)| {
            let op = MOpcode::ALL[index];
            let record = Record {
                rs1: words[0],
                rs2: words[1],
                rd: words[2],
                advice: words[3],
                position,
                zero_divisor: flags[0],
                overflow: flags[1],
                keys_differ: flags[2],
            };
            below_bound(op, Relation::<BigInt>::new(op.class()).residuals(&record))
        })
        .unwrap();
}

/// Every view at `0, 1, h-1, h, m-2, m-1` (flags at `0, 1`): no residual
/// reaches `2^D`, and the largest needs exactly `D` bits, so `D` is tight.
// keep: (c) integer residual bounds are tight
#[test]
fn corner_assignments_attain_the_bound() {
    for op in MOpcode::ALL {
        let class = op.class();
        let w = class.width();
        let h = 1 << w.sign_bit();
        let corners: Vec<Vec<u64>> = class
            .views()
            .iter()
            .map(|view| match view.kind.width(w) {
                1 => vec![0, 1],
                _ => vec![0, 1, h - 1, h, w.mask() - 1, w.mask()],
            })
            .collect();
        let mut largest = 0;
        let mut values = vec![0; corners.len()];
        let mut index = vec![0; corners.len()];
        loop {
            for ((value, &i), choices) in values.iter_mut().zip(&index).zip(&corners) {
                *value = choices[i];
            }
            for residual in residuals(class, &values) {
                assert!(
                    residual.bits() <= class.residual_bits(),
                    "{op:?} {values:?}"
                );
                largest = largest.max(residual.bits());
            }
            let Some(view) = (0..index.len()).find(|&view| index[view] + 1 < corners[view].len())
            else {
                break;
            };
            index[view] += 1;
            index[..view].fill(0);
        }
        assert_eq!(largest, class.residual_bits(), "{op:?}");
    }
}
