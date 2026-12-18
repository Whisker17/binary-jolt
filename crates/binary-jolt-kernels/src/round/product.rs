//! Products of linear factors are assembled as quadratics and evaluated at binary-field nodes.

use super::recipe::{self, Additive, Arithmetic, BinaryArithmetic, Constants};
use jolt_field::F128;

/// CPU interpretation of the binary-field recipes.
pub struct BinaryField;

impl Additive for BinaryField {
    type Value = F128;

    #[inline]
    fn add(&self, left: F128, right: F128) -> F128 {
        left + right
    }
    #[inline]
    fn sub(&self, left: F128, right: F128) -> F128 {
        left - right
    }
}

impl Constants for BinaryField {
    #[inline]
    fn one(&self) -> F128 {
        F128::from_raw(1)
    }
}

impl Arithmetic for BinaryField {
    #[inline]
    fn mul(&self, left: F128, right: F128) -> F128 {
        left * right
    }
}

impl BinaryArithmetic for BinaryField {
    #[inline]
    fn mul_x(&self, value: F128) -> F128 {
        value.mul_x()
    }
}

/// Ascending coefficients of `(left[0] + X left[1]) (right[0] + X right[1])`.
/// Karatsuba uses exactly three field multiplications. A loop over pairs uses
/// [`quadratic_at_nodes`] and multiplies the resulting values pointwise.
#[inline]
pub fn quadratic(left: [F128; 2], right: [F128; 2]) -> [F128; 3] {
    recipe::quadratic(&BinaryField, left, right)
}

/// Multiplies ascending coefficients by `constant + slope * X` in place.
/// The caller supplies at least one input coefficient and one extra slot at the end.
#[inline]
pub fn multiply_linear(product: &mut [F128], [constant, slope]: [F128; 2]) {
    let degree = product.len() - 1;
    product[degree] = product[degree - 1] * slope;
    for power in (1..degree).rev() {
        product[power] = product[power] * constant + product[power - 1] * slope;
    }
    product[0] *= constant;
}

/// Values of `q(t) = a + b*t + c*t^2` at raw nodes 2 through 8, in that order.
/// Write `X` for the field generator: `q(2) = a + X*(b + X*c)`,
/// `q(4) = a + X^2*(b + X^2*c)`, `q(3) = q(2) + b + c`,
/// `q(5) = q(4) + b + c`, `q(6) = q(2) + q(4) + a`,
/// `q(7) = q(6) + b + c` because squaring is additive, and
/// `q(8) = a + X^3*(b + X^3*c)`.
/// Uses nine `mul_x` shifts and otherwise XORs, without field multiplications:
/// `X*c` is shared, so nodes 2 and 3 alone take two shifts.
/// A caller wanting fewer nodes reads a prefix, fixing its length outside the
/// loop over pairs so the compiler can discard unused values.
#[inline]
pub fn quadratic_at_nodes(q: [F128; 3]) -> [F128; 7] {
    recipe::quadratic_at_nodes(&BinaryField, q)
}

/// Values of `l(t) = a + b*t` at raw nodes 2 through 8, in that order.
/// With `X` the field generator, `l(2) = a + X*b`, `l(4) = a + X^2*b`,
/// `l(3) = l(2) + b`, `l(5) = l(4) + b`, `l(6) = l(2) + l(4) + a`,
/// `l(7) = l(6) + b`, and `l(8) = a + X^3*b`. Uses three `mul_x` shifts and otherwise XORs,
/// without field multiplications. A caller wanting fewer nodes reads a prefix,
/// fixing its length outside the loop over pairs.
#[inline]
pub fn linear_at_nodes(l: [F128; 2]) -> [F128; 7] {
    recipe::linear_at_nodes(&BinaryField, l)
}
