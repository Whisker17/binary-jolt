use super::recipe::{self, Endpoint};
use super::BinaryField;
use jolt_field::F128;

#[test]
fn product_recipe_nodes_match_factor_evaluations() {
    for raw in [0, 1, 1 << 127, u128::MAX] {
        let values = [F128::from_raw(raw), F128::from_raw(raw ^ 0x13)];
        let slopes = [F128::from_raw(raw ^ 0x25), F128::from_raw(raw ^ 0x3b)];
        let polynomial =
            recipe::quadratic(&BinaryField, [values[0], slopes[0]], [values[1], slopes[1]]);
        for (i, actual) in recipe::quadratic_at_nodes(&BinaryField, polynomial)
            .into_iter()
            .enumerate()
        {
            let x = F128::from_raw(i as u128 + 2);
            let expected = (values[0] + x * slopes[0]) * (values[1] + x * slopes[1]);
            assert_eq!(actual, expected);
        }
        for endpoint in [Endpoint::Zero, Endpoint::One] {
            let nodes = [endpoint.select(0, 1), 2, 3, 4];
            let actual = recipe::product_pair(&BinaryField, values, slopes, endpoint);
            for (actual, raw_node) in actual.into_iter().zip(nodes) {
                let x = F128::from_raw(raw_node);
                assert_eq!(
                    actual,
                    (values[0] + x * slopes[0]) * (values[1] + x * slopes[1])
                );
            }
        }
        for (i, actual) in recipe::linear_at_nodes(&BinaryField, values)
            .into_iter()
            .enumerate()
        {
            assert_eq!(
                actual,
                values[0] + F128::from_raw(i as u128 + 2) * values[1]
            );
        }
    }
}

#[test]
fn binary_attachment_recipe_matches_product_defining_sum() {
    let pairs = [([2, 7], [11, 19]), ([23, 0], [0, 31]), ([0, 37], [41, 0])]
        .map(|(weights, values)| (weights.map(F128::from_raw), values.map(F128::from_raw)));
    let mut sums = [F128::from_raw(0); 2];
    for (weights, values) in pairs {
        let products = recipe::bit_product(&BinaryField, weights, values);
        for (sum, product) in sums.iter_mut().zip(products) {
            *sum += product.evaluate(&BinaryField);
        }
    }
    let evaluate = |x: F128| {
        pairs
            .iter()
            .map(|(w, v)| (w[0] + x * (w[0] + w[1])) * (v[0] + x * (v[0] + v[1])))
            .sum::<F128>()
    };
    let claim = evaluate(F128::from_raw(0)) + evaluate(F128::from_raw(1));
    let coefficients = recipe::binary_attachment(&BinaryField, claim, sums);
    for x in [0, 1, 2, 17, u128::MAX].map(F128::from_raw) {
        assert_eq!(
            coefficients[0] + x * (coefficients[1] + x * coefficients[2]),
            evaluate(x)
        );
    }
}
