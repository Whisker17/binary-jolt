//! Sum-of-products rounds for the bridge's record member.

mod certificate;

pub(super) use certificate::CertificateRounds;

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "tests assert successful setup")]

    use binary_jolt_kernels::round::{DenseProducts, ProductTerm as Term};
    use binary_jolt_verifier::bitz::bridge::records::RecordRelation;
    use binary_jolt_verifier::points::equality_table;
    use jolt_field::{One, Zero, F128};
    use jolt_poly::UnivariatePoly;

    fn table(seed: u128, length: usize) -> Vec<F128> {
        (0..length as u128)
            .map(|x| {
                F128::from_raw((seed ^ x).wrapping_mul(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835))
            })
            .collect()
    }

    /// The rounds reduce the hypercube sum to the product of the tables'
    /// multilinear extensions at the challenges, the sum-check identity.
    #[test]
    fn the_rounds_reduce_to_the_product_of_extensions() {
        let rounds = 4;
        let tables = (0..RecordRelation::MAX_DEGREE as u128)
            .map(|seed| table(seed + 1, 1 << rounds))
            .collect::<Vec<_>>();
        let terms = vec![
            Term {
                coefficient: F128::from_raw(5),
                factors: vec![0, 1, 2],
            },
            Term {
                coefficient: F128::from_raw(9),
                factors: vec![1],
            },
            Term {
                coefficient: F128::from_raw(17),
                factors: (0..RecordRelation::MAX_DEGREE).collect(),
            },
            Term {
                coefficient: F128::one(),
                factors: Vec::new(),
            },
        ];
        let mut prover =
            DenseProducts::<{ RecordRelation::MAX_DEGREE + 1 }>::new(tables.clone(), terms, rounds)
                .unwrap();
        let mut claim = prover.sum();
        let mut point = Vec::new();
        for round in 0..rounds {
            let message = UnivariatePoly::new(prover.message());
            assert_eq!(
                message.evaluate(F128::zero()) + message.evaluate(F128::one()),
                claim
            );
            let challenge = F128::from_raw(0x1234_5678 + round as u128);
            claim = message.evaluate(challenge);
            point.push(challenge);
            prover.bind(challenge).unwrap();
        }
        let eq = equality_table(&point).unwrap();
        let extension = |table: &[F128]| table.iter().zip(&eq).map(|(&v, &w)| v * w).sum::<F128>();
        let values = tables.iter().map(|t| extension(t)).collect::<Vec<_>>();
        assert_eq!(prover.values(), values);
        assert_eq!(
            claim,
            F128::from_raw(5) * values[0] * values[1] * values[2]
                + F128::from_raw(9) * values[1]
                + F128::from_raw(17) * values.iter().copied().product::<F128>()
                + F128::one()
        );
    }
}
