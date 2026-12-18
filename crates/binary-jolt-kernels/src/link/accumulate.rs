use super::{fused::multiply, ProductTerm, ZERO};
use jolt_field::F128;

#[inline]
pub(super) fn accumulate_terms(
    terms: &[ProductTerm],
    skip: Option<usize>,
    pair: impl Fn(usize) -> [F128; 2],
    product: &mut [F128],
    total: &mut [F128],
) {
    'term: for term in terms {
        product.fill(ZERO);
        product[0] = F128::from_raw(1);
        let mut degree = 0;
        for &column in term.factors.iter().filter(|&&column| Some(column) != skip) {
            let [a, b] = pair(column);
            if a == b {
                if a == ZERO {
                    continue 'term;
                }
                for value in &mut product[..=degree] {
                    *value = multiply(a, *value);
                }
            } else {
                // Later linear factors cannot lower a discarded monomial's degree.
                degree = (degree + 1).min(product.len() - 1);
                for index in (1..=degree).rev() {
                    product[index] =
                        multiply(a, product[index]) + multiply(a + b, product[index - 1]);
                }
                product[0] = multiply(a, product[0]);
            }
        }
        for (sum, &value) in total.iter_mut().zip(product.iter().take(degree + 1)) {
            *sum += multiply(term.coefficient, value);
        }
    }
}

pub(super) fn accumulate_weighted(
    terms: &[ProductTerm],
    weight: usize,
    pair: impl Fn(usize) -> [F128; 2],
    product: &mut [F128],
    other: &mut [F128],
    total: &mut [F128],
) {
    other.fill(ZERO);
    accumulate_terms(terms, Some(weight), &pair, product, other);
    let [low, high] = pair(weight);
    let delta = low + high;
    for (degree, sum) in total.iter_mut().enumerate() {
        *sum += multiply(low, other[degree]);
        if degree != 0 {
            *sum += multiply(delta, other[degree - 1]);
        }
    }
}
