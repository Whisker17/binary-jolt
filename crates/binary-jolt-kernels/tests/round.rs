use crate::support::{equalities, point as random_point, rng, ONE, ZERO};
use binary_jolt_kernels::oracle::mle_at;
use binary_jolt_kernels::reduction::{ReductionCore, ReductionLeg};
use binary_jolt_kernels::round::eq::{eq_table, split_eq};
use binary_jolt_kernels::round::{
    coefficients_from_nodes, eval_at_node, linear_at_nodes, quadratic, quadratic_at_nodes,
    RoundError,
};
use jolt_field::{Field, F128};
use jolt_poly::{BindingOrder, EqPolynomial, GruenSplitEqPolynomial};
use jolt_sumcheck::ProveRounds;

// keep: (c) literal vertices pin the low-bit-first order against the shared most-significant-first helpers
#[test]
fn variable_order_matches_literal_vertices_and_shared_conventions() {
    let point = [ZERO, ONE];
    let table = [ZERO, ONE, ZERO, ONE];
    assert_eq!(mle_at(&table, &point).unwrap(), ZERO);
    let weights = eq_table(&point, None);
    assert_eq!(weights, [ZERO, ZERO, ONE, ZERO]);
    assert_eq!(
        weights.iter().zip(table).map(|(&w, g)| w * g).sum::<F128>(),
        ZERO
    );
    assert_eq!(
        split_eq(&point, None)
            .unwrap()
            .round()
            .unwrap()
            .linear_evals(),
        (ONE, ZERO)
    );
    let shared = EqPolynomial::<F128>::evals(&point, None);
    assert_eq!(shared, [ZERO, ONE, ZERO, ZERO]);
    assert_eq!(
        shared.iter().zip(table).map(|(&w, g)| w * g).sum::<F128>(),
        ONE
    );
    assert_eq!(
        GruenSplitEqPolynomial::new(&point, BindingOrder::LowToHigh)
            .round()
            .unwrap()
            .linear_evals(),
        (ZERO, ONE)
    );
    let mut core = ReductionCore::new(
        vec![table.to_vec()],
        vec![ReductionLeg {
            table: 0,
            point: point.to_vec(),
            coefficient: ONE,
            claim: ZERO,
        }],
    )
    .unwrap();
    assert_eq!(
        core.prove_round(None, 0, ZERO).unwrap().coefficients(),
        [ZERO, ONE, ONE]
    );
}

// keep: (c) every split equality round equals the partial sums of its table
#[test]
fn equality_tables_and_split_rounds_match_oracle_on_distinct_coordinates() {
    let mut rng = rng(0x8cb9);
    for variables in 1..=8 {
        let point = random_point(variables, &mut rng);
        let challenges = random_point(variables, &mut rng);
        let expected = equalities(&point);
        for scale in [None, Some(ZERO), Some(F128::from_raw(0x9753))] {
            let scale_value = scale.unwrap_or(ONE);
            let scaled: Vec<_> = expected.iter().map(|&e| scale_value * e).collect();
            assert_eq!(eq_table(&point, scale), scaled);
            let mut split = split_eq(&point, scale).unwrap();
            for round in 0..variables {
                let (at_zero, at_one) = split.round().unwrap().linear_evals();
                for endpoint in [0, 1] {
                    let mut sum = ZERO;
                    for suffix in 0..1 << (variables - round - 1) {
                        let mut at = challenges[..round].to_vec();
                        at.push(F128::from_raw(endpoint as u128));
                        at.extend(
                            (0..variables - round - 1)
                                .map(|i| F128::from_raw(((suffix >> i) & 1) as u128)),
                        );
                        let value = mle_at(&scaled, &at).unwrap();
                        let inner = split.e_in_current();
                        let outer = split.e_out_current();
                        let linear = if endpoint == 0 { at_zero } else { at_one };
                        assert_eq!(
                            value,
                            linear * inner[suffix % inner.len()] * outer[suffix / inner.len()]
                        );
                        sum += value;
                    }
                    assert_eq!(sum, if endpoint == 0 { at_zero } else { at_one });
                }
                split.round_mut().unwrap().bind(challenges[round]);
            }
            assert_eq!(
                split.current_scalar(),
                mle_at(&scaled, &challenges).unwrap()
            );
        }
    }
    for scale in [None, Some(ZERO), Some(F128::from_raw(19))] {
        assert_eq!(eq_table(&[], scale), [scale.unwrap_or(ONE)]);
    }
}

// keep: (c) node interpolation inverts evaluation at every supported degree
#[test]
fn seeded_nodes_recover_coefficients_for_every_degree() {
    let mut rng = rng(0x7743);
    for degree in 2..=9 {
        for _ in 0..32 {
            let coefficients = random_point(degree + 1, &mut rng);
            let at = |raw| {
                coefficients
                    .iter()
                    .rev()
                    .fold(ZERO, |acc, &c| acc * F128::from_raw(raw) + c)
            };
            let nodes: Vec<_> = (2..degree).map(|raw| at(raw as u128)).collect();
            let recovered = coefficients_from_nodes(
                degree,
                coefficients[0],
                coefficients[degree],
                at(1),
                &nodes,
            )
            .unwrap();
            assert_eq!(recovered.len(), degree + 1);
            assert_eq!(recovered, coefficients);
            for node in 0..=8 {
                assert_eq!(eval_at_node(&coefficients, node), at(u128::from(node)));
            }
        }
    }
}

// keep: (c) quadratic products and their unrolled node values equal the field definition
#[test]
fn quadratics_and_node_values_equal_coefficient_products() {
    let mut rng = rng(0x39ed);
    let at = |coefficients: &[F128], x: F128| {
        coefficients.iter().rev().fold(ZERO, |sum, &c| sum * x + c)
    };
    for _ in 0..128 {
        let [a, b, c, d] = std::array::from_fn(|_| F128::random(&mut rng));
        assert_eq!(quadratic([a, b], [c, d]), [a * c, a * d + b * c, b * d]);
        for coefficients in [[a, b, c], [a, b, ZERO], [a, ZERO, c], [a, a, a]] {
            for (i, value) in quadratic_at_nodes(coefficients).into_iter().enumerate() {
                assert_eq!(value, at(&coefficients, F128::from_raw(i as u128 + 2)));
            }
            let linear = [coefficients[0], coefficients[1]];
            for (i, value) in linear_at_nodes(linear).into_iter().enumerate() {
                assert_eq!(value, at(&linear, F128::from_raw(i as u128 + 2)));
            }
        }
    }
}

// keep: (e) each malformed round shape keeps its typed error
#[test]
fn invalid_round_geometry_returns_typed_errors() {
    for degree in [1, 10, usize::MAX] {
        assert_eq!(
            coefficients_from_nodes(degree, ZERO, ZERO, ZERO, &[]),
            Err(RoundError::Degree { degree })
        );
    }
    assert_eq!(
        coefficients_from_nodes(5, ZERO, ZERO, ZERO, &[ZERO; 2]),
        Err(RoundError::Nodes {
            expected: 3,
            actual: 2
        })
    );
    assert_eq!(
        coefficients_from_nodes(2, ZERO, ZERO, ZERO, &[ZERO]),
        Err(RoundError::Nodes {
            expected: 0,
            actual: 1
        })
    );
    assert!(matches!(split_eq(&[], None), Err(RoundError::EmptyPoint)));
}
