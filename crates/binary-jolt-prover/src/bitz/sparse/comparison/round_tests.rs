#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "valid fixed comparison inputs and array geometry"
)]

use super::ComparisonKernel;
use binary_jolt_arith::integer::{Key, MOpcode, Record, ViewKind};
use binary_jolt_verifier::bitz::piop::{Block, ClassKind};
use binary_jolt_verifier::bitz::sparse::{ComparisonRelation, SparseError};
use binary_jolt_verifier::points::{eq, equality_table};
use jolt_field::{One, Zero, F128};
use jolt_sumcheck::prover::ProveRounds;

fn check_rounds_and_endpoints(opcode: MOpcode, records: &[Record], log_capacity: usize) {
    let capacity = 1 << log_capacity;
    let comparison = *opcode.class().comparison().unwrap();
    let relation = ComparisonRelation {
        comparison,
        tau: (0..log_capacity)
            .map(|bit| F128::from_raw((bit as u128 + 5) << 71 | 7))
            .collect(),
        xi: std::array::from_fn(|i| F128::from_raw((i as u128 + 11) << 89 | 9)),
        alpha: F128::from_raw(71),
        beta: F128::from_raw(101),
    };
    let block = Block {
        kind: ClassKind::M(opcode),
        records: records.len() as u64,
        log_capacity,
        offset: 0,
    };
    let mut kernel = ComparisonKernel::new(block, records, relation.clone(), log_capacity).unwrap();
    let width = opcode.width();
    let views = [comparison.left, comparison.right].map(|key| match key {
        Key::Word(word) => ViewKind::Word(word),
        Key::Complement { word, sign } => ViewKind::Complement { word, sign },
    });
    let records: Vec<_> = records
        .iter()
        .copied()
        .chain(std::iter::repeat(opcode.dummy()))
        .take(capacity)
        .map(|record| {
            let [left, right] = views.map(|view| view.value(width, &record));
            let position: [F128; 6] =
                std::array::from_fn(|i| F128::from_raw(u128::from((record.position >> i) & 1)));
            let values = [
                F128::zero(),
                F128::zero(),
                F128::from_raw(u128::from((right >> record.position) & 1)),
                F128::one(),
                F128::one(),
                F128::from_raw(u128::from(record.keys_differ)),
                F128::from_raw(u128::from(record.zero_divisor)),
                F128::from_raw(u128::from(width.sign(record.rs2))),
            ];
            (left, right, position, values)
        })
        .collect();
    let equalities = equality_table(&relation.tau).unwrap();
    let lift = |word: u64, weights: &[F128]| -> F128 {
        weights
            .iter()
            .enumerate()
            .filter(|(i, _)| (word >> i) & 1 != 0)
            .map(|(_, &weight)| weight)
            .sum()
    };
    let mut bit = [F128::zero(); 6];
    let position_zero = [F128::zero(); 6];
    for round in 0..6 {
        for (trial, actual) in kernel.bit_evaluations().unwrap().into_iter().enumerate() {
            let mut expected = F128::zero();
            bit[round] = F128::from_raw(trial as u128);
            for suffix in 0..1usize << (5 - round) {
                for (i, value) in bit[round + 1..].iter_mut().enumerate() {
                    *value = F128::from_raw(((suffix >> i) & 1) as u128);
                }
                let weights = equality_table(&bit).unwrap();
                for (&(left, right, position, mut values), &eq) in records.iter().zip(&equalities) {
                    for (value, word) in values.iter_mut().zip([left, right]) {
                        *value = lift(word, &weights);
                    }
                    expected += relation.evaluate(&bit, &position, eq, &values).unwrap();
                    // The position indicators select the record position. The target also
                    // contributes at position zero, even when the record position differs.
                    if position != position_zero {
                        values[3] = F128::from_raw(u128::from(position[..3] == position_zero[..3]));
                        values[4] = F128::from_raw(u128::from(position[3..] == position_zero[3..]));
                        expected += relation
                            .evaluate(&bit, &position_zero, eq, &values)
                            .unwrap();
                    }
                }
            }
            assert_eq!(actual, expected, "{opcode:?} round {round} node {trial}");
        }
        bit[round] = F128::from_raw((1 << 79) | (round as u128 + 11));
        kernel.bind(round, bit[round]).unwrap();
    }
    let bit_weights = equality_table(&bit).unwrap();
    let coefficients = records
        .iter()
        .map(|&(left, right, _, mut values)| {
            values[0] = lift(left, &bit_weights);
            values[1] = lift(right, &bit_weights);
            values
        })
        .collect::<Vec<_>>();
    let mut position = [F128::zero(); 6];
    for round in 0..6 {
        for (trial, actual) in kernel
            .position_evaluations()
            .unwrap()
            .into_iter()
            .enumerate()
        {
            let mut expected = F128::zero();
            position[round] = F128::from_raw(trial as u128);
            for suffix in 0..1usize << (5 - round) {
                for (i, value) in position[round + 1..].iter_mut().enumerate() {
                    *value = F128::from_raw(((suffix >> i) & 1) as u128);
                }
                let weights = equality_table(&position).unwrap();
                for ((&(_, right, source_position, _), &weight), &values) in
                    records.iter().zip(&equalities).zip(&coefficients)
                {
                    let mut values = values;
                    values[2] = lift(right, &weights);
                    values[3] = eq(&position[..3], &source_position[..3]).unwrap();
                    values[4] = eq(&position[3..], &source_position[3..]).unwrap();
                    expected += relation.evaluate(&bit, &position, weight, &values).unwrap();
                }
            }
            assert_eq!(
                actual, expected,
                "{opcode:?} position round {round} node {trial}"
            );
        }
        position[round] = F128::from_raw((1 << 67) | (round as u128 + 13));
        kernel.bind(round + 6, position[round]).unwrap();
    }
    let position_weights = equality_table(&position).unwrap();
    let source_values = records
        .iter()
        .zip(coefficients)
        .map(|(&(_, right, source_position, _), mut values)| {
            values[2] = lift(right, &position_weights);
            values[3] = eq(&position[..3], &source_position[..3]).unwrap();
            values[4] = eq(&position[3..], &source_position[3..]).unwrap();
            values
        })
        .collect::<Vec<_>>();
    let public = relation.bind_bits(&bit, &position).unwrap();
    let mut record_point = vec![F128::zero(); log_capacity];
    let evaluate_endpoints = |weights: &[F128], start: usize| {
        let mut endpoints = [F128::zero(); 8];
        for (&weight, values) in weights.iter().zip(&source_values[start..]) {
            for (sum, &value) in endpoints.iter_mut().zip(values) {
                *sum += value * weight;
            }
        }
        endpoints
    };
    let mut previous = None;
    let mut claim = F128::zero();
    for round in 0..log_capacity {
        let message = kernel.prove_round(previous, 12 + round, claim).unwrap();
        assert_eq!(
            kernel.prove_round(None, 12 + round, claim).unwrap(),
            message
        );
        for trial in 0..6 {
            let node = F128::from_raw(trial as u128);
            record_point[round] = node;
            let weights = equality_table(&record_point[..=round]).unwrap();
            let mut expected = F128::zero();
            for suffix in 0..capacity / weights.len() {
                for (i, value) in record_point[round + 1..].iter_mut().enumerate() {
                    *value = F128::from_raw(((suffix >> i) & 1) as u128);
                }
                let values = evaluate_endpoints(&weights, suffix * weights.len());
                expected += public.evaluate(eq(&relation.tau, &record_point).unwrap(), &values);
            }
            assert_eq!(
                message.evaluate(node),
                expected,
                "{opcode:?} record round {round} node {trial}"
            );
        }
        let challenge = F128::from_raw((1 << 90) | (round as u128 + 5));
        record_point[round] = challenge;
        previous = Some(challenge);
        claim = message.evaluate(challenge);
    }
    if let Some(point) = previous {
        kernel.finish_rounds(point).unwrap();
    }
    let weights = equality_table(&record_point).unwrap();
    assert_eq!(kernel.endpoints().unwrap(), evaluate_endpoints(&weights, 0));
}

#[test]
fn comparison_rounds_and_endpoints_match_padded_signed_and_unsigned_records() {
    let operands = [
        (17, 0),
        (u64::MAX - 12, 0),
        (21, 5),
        (u64::MAX - 22, 3),
        (0, u64::MAX),
        (0x9123_4567_cdef_0123, 0x8abc_def0_1234_5678),
        (0x12_3456, 1 << 63),
        (1 << 63, u64::MAX),
        (1 << 31, u64::MAX),
    ];
    for opcode in [MOpcode::DIV, MOpcode::DIVW, MOpcode::DIVU] {
        check_rounds_and_endpoints(
            opcode,
            &operands.map(|(left, right)| opcode.encode(left, right)),
            4,
        );
    }
}

#[test]
fn comparison_rounds_and_endpoints_match_dense_signed_division() {
    let opcode = MOpcode::DIV;
    let records: Vec<_> = (0..1024).map(|i| opcode.encode(8 * i, 8)).collect();
    check_rounds_and_endpoints(opcode, &records, 10);
    check_rounds_and_endpoints(opcode, &records[..513], 10);
}

#[test]
fn comparison_rounds_and_endpoints_cover_every_position_and_boolean_flag_cohort() {
    let mut seed = 0x553a_429d_7c10_f9bbu64;
    let mut random_word = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for opcode in [MOpcode::DIV, MOpcode::DIVW, MOpcode::DIVU] {
        let records: Vec<_> = (0..64)
            .map(|position| {
                let mut record = opcode.encode(random_word(), random_word());
                record.position = position;
                record.keys_differ = random_word() & 1 != 0;
                record.zero_divisor = random_word() & 1 != 0;
                record
            })
            .collect();
        check_rounds_and_endpoints(opcode, &[], 0);
        check_rounds_and_endpoints(opcode, &records[..1], 0);
        for live in [0, 1, 64] {
            check_rounds_and_endpoints(opcode, &records[..live], 6);
        }
    }
}

#[test]
fn comparison_constructor_checks_record_domain_against_pointer_width() {
    let block = Block {
        kind: ClassKind::M(MOpcode::DIV),
        records: 0,
        log_capacity: 32,
        offset: 0,
    };
    let relation = ComparisonRelation {
        comparison: *MOpcode::DIV.class().comparison().unwrap(),
        tau: vec![F128::zero(); block.log_capacity],
        xi: [F128::zero(); 6],
        alpha: F128::zero(),
        beta: F128::zero(),
    };
    let result = ComparisonKernel::new(block, &[], relation, block.log_capacity);
    if usize::BITS == 32 {
        assert!(matches!(result, Err(SparseError::Shape)));
    } else {
        assert!(result.is_ok());
    }
}
