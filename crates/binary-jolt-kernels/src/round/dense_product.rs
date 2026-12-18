//! Low-first dense sum-of-products operations for checked factor lists.

use super::{fold_adjacent, multiply_linear, recipe, BinaryField};
use crate::fold::DenseFoldError;
use jolt_field::{One, Zero, F128};
use rayon::prelude::*;
use thiserror::Error;

/// An invalid dense sum-of-products table or term.
#[derive(Debug, Error)]
pub enum ProductError {
    #[error("cannot represent a table for {rounds} rounds")]
    Rounds { rounds: usize },
    #[error("product table has {actual} entries, expected {expected}")]
    Length { expected: usize, actual: usize },
    #[error("degree {degree} cannot fit in {coefficients} coefficients")]
    Degree { degree: usize, coefficients: usize },
    #[error("factor {factor} is outside {tables} tables")]
    Factor { factor: usize, tables: usize },
    #[error("product table bank is empty")]
    EmptyTables,
}

/// Pairs below this many run on one thread.
const MIN_PARALLEL_PAIRS: usize = 1 << 10;

/// One term `coefficient · Π factors` over the tables.
pub struct ProductTerm {
    pub coefficient: F128,
    pub factors: Vec<usize>,
}

/// A sum of products of equal-length tables, with at most `N` coefficients.
pub struct DenseProducts<const N: usize> {
    tables: Vec<Vec<F128>>,
    product: ProductNode,
}

/// A sum of a constant and one polynomial per distinct leading factor.
#[derive(Default)]
struct ProductNode {
    constant: F128,
    degree: usize,
    children: Vec<(usize, ProductNode)>,
}

/// A sum of a constant and products of one table with a child node.
#[derive(Clone, Copy)]
pub struct ProductNodeView<'a>(&'a ProductNode);

impl<'a> ProductNodeView<'a> {
    pub fn constant(self) -> F128 {
        self.0.constant
    }

    pub fn children(self) -> impl ExactSizeIterator<Item = (usize, Self)> + 'a {
        self.0
            .children
            .iter()
            .map(|(factor, child)| (*factor, Self(child)))
    }
}

impl ProductNode {
    fn insert(&mut self, coefficient: F128, factors: &[usize]) {
        self.degree = self.degree.max(factors.len());
        let Some((&factor, rest)) = factors.split_first() else {
            self.constant += coefficient;
            return;
        };
        if let Some((_, child)) = self.children.iter_mut().find(|(index, _)| *index == factor) {
            child.insert(coefficient, rest);
        } else {
            let mut child = Self::default();
            child.insert(coefficient, rest);
            self.children.push((factor, child));
        }
    }

    fn evaluate(&self, value: &impl Fn(usize) -> F128) -> F128 {
        self.children
            .iter()
            .fold(self.constant, |sum, (factor, child)| {
                sum + value(*factor) * child.evaluate(value)
            })
    }

    fn scratch_len(&self) -> usize {
        match self.children.as_slice() {
            [(_, child)] => child.scratch_len(),
            children => children
                .iter()
                .map(|(_, child)| child.degree + 2 + child.scratch_len())
                .max()
                .unwrap_or(0),
        }
    }

    fn write_coefficients(
        &self,
        linear: &impl Fn(usize) -> [F128; 2],
        output: &mut [F128],
        scratch: &mut [F128],
    ) {
        if let [(factor, child)] = self.children.as_slice() {
            child.write_product(*factor, linear, output, scratch);
            output[0] += self.constant;
            return;
        }
        output.fill(F128::zero());
        output[0] = self.constant;
        for (factor, child) in &self.children {
            let (product, scratch) = scratch.split_at_mut(child.degree + 2);
            child.write_product(*factor, linear, product, scratch);
            for (slot, &value) in output.iter_mut().zip(product.iter()) {
                *slot += value;
            }
        }
    }

    fn write_product(
        &self,
        factor: usize,
        linear: &impl Fn(usize) -> [F128; 2],
        product: &mut [F128],
        scratch: &mut [F128],
    ) {
        let restriction = linear(factor);
        if self.degree == 0 && self.constant == F128::one() {
            product.copy_from_slice(&restriction);
        } else {
            self.write_coefficients(linear, &mut product[..=self.degree], scratch);
            multiply_linear(product, restriction);
        }
    }
}

impl<const N: usize> DenseProducts<N> {
    /// Rejects an empty table bank, tables that are not all of length
    /// `2^rounds`, an absent factor, or a term with degree at least `N`.
    pub fn new(
        tables: Vec<Vec<F128>>,
        terms: Vec<ProductTerm>,
        rounds: usize,
    ) -> Result<Self, ProductError> {
        let length = u32::try_from(rounds)
            .ok()
            .and_then(|rounds| 1_usize.checked_shl(rounds))
            .ok_or(ProductError::Rounds { rounds })?;
        if tables.is_empty() {
            return Err(ProductError::EmptyTables);
        }
        for table in &tables {
            if table.len() != length {
                return Err(ProductError::Length {
                    expected: length,
                    actual: table.len(),
                });
            }
        }
        let degree = terms
            .iter()
            .map(|term| term.factors.len())
            .max()
            .unwrap_or(0);
        if degree >= N {
            return Err(ProductError::Degree {
                degree,
                coefficients: N,
            });
        }
        for &factor in terms.iter().flat_map(|term| &term.factors) {
            if factor >= tables.len() {
                return Err(ProductError::Factor {
                    factor,
                    tables: tables.len(),
                });
            }
        }
        let mut product = ProductNode::default();
        for term in terms {
            product.insert(term.coefficient, &term.factors);
        }
        Ok(Self { tables, product })
    }

    pub fn device_view(&self) -> (&[Vec<F128>], ProductNodeView<'_>) {
        (&self.tables, ProductNodeView(&self.product))
    }

    /// `Σ_x Σ_k c_k Π T_f(x)` over the unbound tables.
    pub fn sum(&self) -> F128 {
        let tables = &self.tables;
        let length = tables.first().map_or(0, Vec::len);
        (0..length)
            .into_par_iter()
            .with_min_len(MIN_PARALLEL_PAIRS)
            .map(|x| self.product.evaluate(&|factor| tables[factor][x]))
            .sum()
    }

    /// Every table's value once all rounds are bound.
    pub fn values(&self) -> Vec<F128> {
        self.tables
            .iter()
            .map(|table| table.first().copied().unwrap_or_default())
            .collect()
    }

    pub fn bind(&mut self, challenge: F128) -> Result<(), DenseFoldError> {
        for table in &mut self.tables {
            fold_adjacent(table, challenge)?;
        }
        Ok(())
    }

    /// The round polynomial in coefficient form: each factor restricted to the
    /// round variable is `lo + X·(hi - lo)`.
    pub fn message(&self) -> Vec<F128> {
        let tables = &self.tables;
        let pairs = tables.first().map_or(0, |table| table.len() / 2);
        let width = self.product.degree + 1;
        let scratch_len = self.product.scratch_len();
        let coefficients = (0..pairs)
            .into_par_iter()
            .with_min_len(MIN_PARALLEL_PAIRS)
            .fold(
                || ([F128::zero(); N], vec![F128::zero(); width + scratch_len]),
                |(mut sum, mut workspace), pair| {
                    let linear = |factor: usize| {
                        let table = &tables[factor];
                        recipe::linear(&BinaryField, [table[2 * pair], table[2 * pair + 1]])
                    };
                    let (product, scratch) = workspace.split_at_mut(width);
                    self.product.write_coefficients(&linear, product, scratch);
                    for (slot, &value) in sum.iter_mut().zip(product.iter()) {
                        *slot += value;
                    }
                    (sum, workspace)
                },
            )
            .map(|(sum, _)| sum)
            .reduce(
                || [F128::zero(); N],
                |mut left, right| {
                    for (slot, value) in left.iter_mut().zip(right) {
                        *slot += value;
                    }
                    left
                },
            );
        coefficients[..width].to_vec()
    }
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "fixtures have valid product geometry")]

    use super::{DenseProducts, ProductError, ProductTerm};
    use jolt_field::{Zero, F128};
    use jolt_poly::UnivariatePoly;

    #[test]
    fn empty_table_banks_are_rejected() {
        for rounds in 0..=3 {
            for terms in [
                Vec::new(),
                vec![ProductTerm {
                    coefficient: F128::from_raw(7),
                    factors: Vec::new(),
                }],
            ] {
                assert!(matches!(
                    DenseProducts::<1>::new(Vec::new(), terms, rounds),
                    Err(ProductError::EmptyTables)
                ));
            }
        }
    }

    #[test]
    fn constant_terms_use_the_nonempty_table_domain() {
        let constant = F128::from_raw(7);
        for rounds in 0..=3 {
            let unused = (0..1_u128 << rounds)
                .map(|row| F128::from_raw(11 + row))
                .collect();
            let mut product = DenseProducts::<1>::new(
                vec![unused],
                vec![ProductTerm {
                    coefficient: constant,
                    factors: Vec::new(),
                }],
                rounds,
            )
            .unwrap();
            for remaining in (0..=rounds).rev() {
                let expected_sum = (0..1_usize << remaining).map(|_| constant).sum::<F128>();
                assert_eq!(product.sum(), expected_sum);
                if remaining == 0 {
                    break;
                }
                let message = product.message();
                assert_eq!(message.len(), 1);
                for point in [0, 1, 9].map(F128::from_raw) {
                    let expected = (0..1_usize << (remaining - 1))
                        .map(|_| constant)
                        .sum::<F128>();
                    let actual = message
                        .iter()
                        .rev()
                        .fold(F128::zero(), |value, &coefficient| {
                            value * point + coefficient
                        });
                    assert_eq!(actual, expected);
                }
                product.bind(F128::from_raw(13)).unwrap();
            }
        }
    }

    #[test]
    fn shared_factors_preserve_round_coefficients_and_width() {
        let table = |seed| [seed, seed + 7, seed + 11, seed + 21].map(F128::from_raw);
        let [a, b, c] = [3, 10, 19].map(table);
        let term = |coefficient, factors: &[usize]| ProductTerm {
            coefficient: F128::from_raw(coefficient),
            factors: factors.to_vec(),
        };
        let product = DenseProducts::<5>::new(
            vec![a.to_vec(), b.to_vec(), c.to_vec()],
            vec![
                term(3, &[0, 1]),
                term(2, &[0, 1, 2]),
                term(9, &[0, 2, 2]),
                term(4, &[]),
                term(5, &[0, 1, 2, 2]),
                term(5, &[0, 1, 2, 2]),
            ],
            2,
        )
        .unwrap();
        let message = UnivariatePoly::new(product.message());
        assert_eq!(message.coefficients().len(), 5);
        assert_eq!(message.coefficients()[4], F128::zero());
        for x in [0, 1, 2, 3, 4].map(F128::from_raw) {
            let expected = (0..2)
                .map(|pair| {
                    let restrict = |table: [F128; 4]| {
                        let [lo, hi] = [table[2 * pair], table[2 * pair + 1]];
                        lo + x * (hi - lo)
                    };
                    let [a, b, c] = [a, b, c].map(restrict);
                    a * (b * (F128::from_raw(3) + F128::from_raw(2) * c)
                        + F128::from_raw(9) * c * c)
                        + F128::from_raw(4)
                })
                .sum::<F128>();
            assert_eq!(message.evaluate(x), expected);
        }
    }
}
