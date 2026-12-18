#![expect(
    clippy::unwrap_used,
    reason = "independent algebraic fixtures fail on a contract error"
)]

use super::{
    ValueGroupEngine, ValueGroupPlan, ValueLt, ValueRoundRecipe, ValueSelectors, ValueSums, ONE,
    ZERO,
};
use crate::oracle::{mle_at, round_polynomial};
use crate::val_evaluation::ValEvaluationError;
use binary_jolt_arith::{Addon, Configuration};
use jolt_field::F128;
use jolt_poly::LtPolynomial;
use jolt_sumcheck::{GroupMemberInput, ProveRounds};
use std::cell::Cell;
use std::io::Error;

fn eq(point: &[F128], index: usize) -> F128 {
    point.iter().enumerate().fold(ONE, |value, (bit, &r)| {
        value * (ONE + r + F128::from_raw(((index >> bit) & 1) as u128))
    })
}

fn at_remaining(table: &[F128], bound: &[F128], index: usize) -> F128 {
    let mut point = bound.to_vec();
    point.extend(
        (bound.len()..table.len().ilog2() as usize)
            .enumerate()
            .map(|(bit, _)| F128::from_raw(((index >> bit) & 1) as u128)),
    );
    mle_at(table, &point).unwrap()
}

/// `registers` is the configuration's register count: cycle `j` writes
/// register `j % registers`.
fn check_recipe(
    recipe: &ValueRoundRecipe<'_>,
    leaves: &[Vec<F128>; 5],
    bound: &[F128],
    registers: usize,
) {
    for j in 0..2 * recipe.pairs {
        let lt = match recipe.lt {
            ValueLt::Split {
                low,
                high,
                equality,
            } => high[j / low.len()] + equality[j / low.len()] * low[j % low.len()],
            ValueLt::Dense(values) => values[j],
            ValueLt::Point {
                point,
                bound: fixed,
            } => {
                assert_eq!(fixed, bound);
                let mut x = fixed.to_vec();
                x.extend(
                    (fixed.len()..point.len())
                        .enumerate()
                        .map(|(bit, _)| F128::from_raw(((j >> bit) & 1) as u128)),
                );
                x.reverse();
                LtPolynomial::evaluate(&x, &point.iter().rev().copied().collect::<Vec<_>>())
            }
        };
        assert_eq!(lt, at_remaining(&leaves[0], bound, j));
        match recipe.selectors {
            ValueSelectors::Lazy {
                width,
                registers: registers_table,
                store,
            }
            | ValueSelectors::Materialise {
                width,
                registers: registers_table,
                store,
            } => {
                assert_eq!(width, 1 << bound.len());
                if recipe.members.registers {
                    assert_eq!(registers_table.len(), width * registers);
                }
                let mut d = ZERO;
                let mut s = ZERO;
                for b in 0..width {
                    let cycle = j * width + b;
                    if recipe.members.registers {
                        d += registers_table[registers * b + cycle % registers];
                    }
                    if cycle % 3 == 0 {
                        s += store[b];
                    }
                }
                if recipe.members.registers {
                    assert_eq!(d, at_remaining(&leaves[1], bound, j));
                }
                assert_eq!(s, at_remaining(&leaves[2], bound, j));
                assert_eq!(
                    matches!(recipe.selectors, ValueSelectors::Materialise { .. }),
                    bound.len() == 4
                );
            }
            ValueSelectors::Dense => assert!(bound.len() > 4),
        }
    }
}

/// Under `rv64i`'s 32 registers and zicclsm's 64, whose cycles at `2^6` write
/// every hidden register.
#[test]
fn shared_group_recipes_and_messages_match_independent_multilinear_definitions() {
    for configuration in [
        Configuration::RV64I,
        Configuration::RV64I.with(Addon::Zicclsm),
    ] {
        shared_group_matches_definitions(configuration);
    }
}

fn shared_group_matches_definitions(configuration: Configuration) {
    let registers_count = configuration.register_count();
    let a_reg: Vec<_> = [0, 1, 3, 5, 7, 9]
        .into_iter()
        .take(configuration.log_register_count())
        .map(F128::from_raw)
        .collect();
    let coefficients = [F128::from_raw(11), F128::from_raw(13)];
    for log_t in [1, 2, 4, 5, 6] {
        let cycles = 1 << log_t;
        let point: Vec<_> = (0..log_t)
            .map(|i| F128::from_raw((i * 5) as u128))
            .collect();
        let leaves = [
            (0..cycles)
                .map(|j| {
                    ((j + 1)..cycles)
                        .map(|k| eq(&point, k))
                        .fold(ZERO, |sum, v| sum + v)
                })
                .collect::<Vec<_>>(),
            (0..cycles)
                .map(|j| eq(&a_reg, j % registers_count))
                .collect(),
            (0..cycles)
                .map(|j| F128::from_raw(u128::from(j % 3 == 0)))
                .collect(),
            (0..cycles)
                .map(|j| F128::from_raw((j * 7 + 3) as u128))
                .collect(),
            (0..cycles)
                .map(|j| F128::from_raw((j * 11 + 1) as u128))
                .collect(),
        ];
        for ((registers, ram, weights), device_lt) in [
            (true, true, [ZERO, ZERO]),
            (true, true, [F128::from_raw(19), F128::from_raw(23)]),
            (true, false, [ONE, ZERO]),
            (false, true, [ZERO, ONE]),
        ]
        .into_iter()
        .flat_map(|case| [false, true].map(move |device_lt| (case, device_lt)))
        {
            let mut engine = if device_lt {
                ValueGroupEngine::with_device_lt(&point, configuration)
            } else {
                ValueGroupEngine::new(&point, configuration)
            }
            .unwrap();
            let mut register_member =
                registers.then(|| engine.registers(&a_reg, [ONE, ZERO]).unwrap());
            let mut ram_member = ram.then(|| engine.ram(coefficients, None).unwrap());
            let members: Vec<_> = [(1, ram), (0, registers)]
                .into_iter()
                .filter(|&(_, selected)| selected)
                .map(|(slot, _)| GroupMemberInput {
                    slot,
                    coefficient: weights[slot],
                    input_claim: ZERO,
                })
                .collect();
            let plan = engine.configure(&members).unwrap();
            assert_eq!(plan.registers, registers);
            assert_eq!(plan.ram, ram);
            let mut bound = Vec::new();
            for round in 0..log_t {
                let polys = [
                    round_polynomial(
                        &[&leaves[0], &leaves[1], &leaves[2], &leaves[3]],
                        &bound,
                        4,
                        |v| v[0] * v[1] * (ONE + v[2]) * v[3],
                    )
                    .unwrap(),
                    round_polynomial(
                        &[&leaves[0], &leaves[4], &leaves[2], &leaves[3]],
                        &bound,
                        4,
                        |v| v[0] * v[1] * v[2] * v[3],
                    )
                    .unwrap(),
                    round_polynomial(&[&leaves[4], &leaves[2], &leaves[3]], &bound, 3, |v| {
                        v[0] * v[1] * v[2]
                    })
                    .unwrap(),
                ];
                let nodes = |slot: usize| {
                    [
                        polys[slot].evaluate(ZERO),
                        polys[slot].evaluate(F128::from_raw(2)),
                        polys[slot].evaluate(F128::from_raw(3)),
                        polys[slot].coefficients()[4],
                    ]
                };
                let sums = ValueSums {
                    registers: nodes(0),
                    ram_value: nodes(1),
                    ram_final: [
                        polys[2].evaluate(ZERO),
                        polys[2].evaluate(F128::from_raw(2)),
                        polys[2].evaluate(F128::from_raw(3)),
                    ],
                };
                let expected: Vec<_> = (0..5)
                    .map(|i| {
                        weights[0] * polys[0].coefficients()[i]
                            + weights[1]
                                * (coefficients[0] * polys[1].coefficients()[i]
                                    + coefficients[1]
                                        * polys[2].coefficients().get(i).copied().unwrap_or(ZERO))
                    })
                    .collect();
                let claim = (0..5).fold(expected[0], |sum, i| sum + expected[i]);
                let bind = bound.last().copied();
                let message = engine
                    .prove_round(bind, round, claim, |recipe| {
                        check_recipe(recipe, &leaves, &bound, registers_count);
                        Ok::<_, Error>(sums)
                    })
                    .unwrap();
                assert_eq!(message.coefficients(), expected);
                for member in register_member.iter_mut().chain(ram_member.iter_mut()) {
                    member.accept_group_round(bind, round).unwrap();
                }
                bound.push(F128::from_raw((round * 13 + 17) as u128));
            }
            let d = mle_at(&leaves[1], &bound).unwrap();
            let s = mle_at(&leaves[2], &bound).unwrap();
            let u = mle_at(&leaves[3], &bound).unwrap();
            let a = mle_at(&leaves[4], &bound).unwrap();
            let lt = mle_at(&leaves[0], &bound).unwrap();
            let last = *bound.last().unwrap();
            assert_eq!(
                engine
                    .finish_rounds(last, || Ok::<_, Error>(([d, s, u, a], 7)))
                    .unwrap(),
                7
            );
            if let Some(member) = &mut register_member {
                member.accept_group_finish(last).unwrap();
                assert_eq!(member.final_values().unwrap(), [d, s, u]);
                assert_eq!(
                    engine.final_native_claim(0).unwrap(),
                    lt * d * (ONE + s) * u
                );
            }
            if let Some(member) = &mut ram_member {
                member.accept_group_finish(last).unwrap();
                assert_eq!(member.final_values().unwrap(), [a, s, u]);
                assert_eq!(
                    engine.final_native_claim(1).unwrap(),
                    (coefficients[0] * lt + coefficients[1]) * a * s * u
                );
            }
        }
    }
}

/// The engine admits exactly the register point width of its configuration.
#[test]
fn register_point_follows_the_configuration_file() {
    let zicclsm = Configuration::RV64I.with(Addon::Zicclsm);
    for configuration in [Configuration::RV64I, zicclsm] {
        // Zicclsm adds no hidden registers, so the point keeps the configured width.
        let expected = configuration.log_register_count();
        for device_lt in [false, true] {
            let mut engine = if device_lt {
                ValueGroupEngine::with_device_lt(&[ONE, ZERO], configuration)
            } else {
                ValueGroupEngine::new(&[ONE, ZERO], configuration)
            }
            .unwrap();
            for coordinates in [expected - 1, expected + 1] {
                assert_eq!(
                    engine
                        .registers(&vec![ZERO; coordinates], [ONE, ZERO])
                        .err(),
                    Some(ValEvaluationError::PointLength {
                        expected,
                        actual: coordinates
                    })
                );
            }
            assert!(engine.registers(&vec![ZERO; expected], [ONE, ZERO]).is_ok());
        }
    }
}

/// The selector controls: 16 branches of S, and of D over the file's registers
/// when the register relation is selected.
#[test]
fn selector_fields_cover_every_branch_of_the_file() {
    let both = ValueGroupPlan {
        registers: true,
        ram: true,
    };
    let ram = ValueGroupPlan {
        registers: false,
        ram: true,
    };
    assert_eq!(both.selector_fields(5), 528);
    assert_eq!(both.selector_fields(6), 1040);
    assert_eq!(ram.selector_fields(5), 16);
    assert_eq!(ram.selector_fields(6), 16);
}

#[test]
fn group_evaluator_admission_is_pure_and_evaluator_failures_are_terminal() {
    assert!(ValueGroupEngine::new(&[], Configuration::RV64I).is_err());
    let mut engine = ValueGroupEngine::new(&[ONE], Configuration::RV64I).unwrap();
    let _ = engine.registers(&[ZERO; 5], [ONE, ZERO]).unwrap();
    assert!(matches!(
        engine.configure(&[]),
        Err(ValEvaluationError::EmptyGroup)
    ));
    assert!(matches!(
        engine.configure(&[GroupMemberInput {
            slot: 1,
            coefficient: ONE,
            input_claim: ZERO
        }]),
        Err(ValEvaluationError::UnregisteredGroupSlot { slot: 1 })
    ));
    let _ = engine
        .configure(&[GroupMemberInput {
            slot: 0,
            coefficient: ZERO,
            input_claim: ZERO,
        }])
        .unwrap();
    let calls = Cell::new(0);
    assert!(engine
        .prove_round(Some(ONE), 0, ZERO, |_| {
            calls.set(calls.get() + 1);
            Ok::<_, Error>(ValueSums::default())
        })
        .is_err());
    assert!(engine
        .finish_rounds(ONE, || {
            calls.set(calls.get() + 1);
            Ok::<_, Error>(([ZERO; 4], ()))
        })
        .is_err());
    assert_eq!(calls.get(), 0);
    assert!(engine
        .prove_round(None, 0, ZERO, |_| {
            calls.set(calls.get() + 1);
            Err::<ValueSums, _>(Error::other("evaluator"))
        })
        .is_err());
    assert_eq!(calls.get(), 1);
    assert!(engine
        .prove_round(None, 0, ZERO, |_| {
            calls.set(calls.get() + 1);
            Ok::<_, Error>(ValueSums::default())
        })
        .is_err());
    assert_eq!(calls.get(), 1);
    assert!(engine.final_native_claim(0).is_err());
}
