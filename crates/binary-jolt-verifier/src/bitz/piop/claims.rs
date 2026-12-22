//! The zerocheck's terminal claims as linear forms in the logical bits, and
//! the batched coefficient table `W` of the bit query.
//!
//! The zerocheck ends with `3E` claims, ordered by equation slot and then
//! [`Side`]. Claim `f` is `const_f(rho) + sum_s w_f(s) x_s`; after the
//! batching coefficients `lambda`, `W = sum_f lambda_f w_f`. On rectangle `k`
//! of block `c`, `W` is a tensor product: slot `i` and bit `first_bit + t`
//! carry `eq(rho, offset_c + i) * D_k[t]`, where [`rectangle_coefficients`]
//! gives `D_k`. Prover and verifier both build `W` from these functions.

use std::ops::Range;

use binary_jolt_arith::integer::bigint::BigintClass;
use binary_jolt_arith::integer::{
    Equation, FormTerm, IntegerClass, LinearForm, Lowering, Operand, SliceRead,
};
use binary_jolt_integer::{ProofPrime, Residue};
use binary_jolt_isa::BigintFlavour;
#[cfg(test)]
use num_bigint::BigInt;

use super::layout::{Block, ClassKind, IntegerLayout, Rectangle};

#[path = "claim_recipe.rs"]
pub(super) mod recipe;

/// One linear form of a rank-one equation slot `A B - C`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Left,
    Right,
    Output,
}

impl Side {
    pub const ALL: [Self; 3] = [Self::Left, Self::Right, Self::Output];
}

/// The position of slot `slot`'s `side` claim among the `3E` terminal claims.
pub fn claim_index(slot: usize, side: Side) -> usize {
    3 * slot + side as usize
}

/// `class`'s form for `side` of equation `slot`, or `None` past its last
/// equation. [`IntegerLayout::new`] admits only rank-one classes.
pub fn slot_form(class: &IntegerClass, slot: usize, side: Side) -> Option<&LinearForm> {
    equation_form(class.equations().get(slot)?, side)
}

pub fn equation_form(equation: &Equation, side: Side) -> Option<&LinearForm> {
    let product = equation.products.first()?;
    Some(match side {
        Side::Left => &product.left,
        Side::Right => &product.right,
        Side::Output => &equation.rhs,
    })
}

/// F_q under a lease, the arithmetic the catalog's forms lower into.
#[derive(Clone, Copy)]
pub struct InField<'a, 'q>(pub &'a ProofPrime<'q>);

impl<'q> InField<'_, 'q> {
    pub(super) fn coefficient(&self, term: &FormTerm) -> Residue<'q> {
        let magnitude = u128::from(term.scale.unsigned_abs());
        if magnitude == 0 {
            return self.0.zero();
        }
        let packed = term.shift.min(magnitude.leading_zeros());
        let mut value = self.0.reduce_u128(magnitude << packed);
        // Consume the remaining shift in units of the Montgomery radix.
        let remaining = term.shift - packed;
        let bits = remaining % u128::BITS;
        if bits != 0 {
            value = self.0.mul(value, self.0.reduce_u128(1 << bits));
        }
        let chunks = remaining / u128::BITS;
        match chunks {
            0 => {}
            1 => value = self.0.mul(value, self.0.radix()),
            _ => {
                value = self
                    .0
                    .mul(value, self.0.pow(self.0.radix(), u128::from(chunks)));
            }
        }
        if term.scale < 0 {
            self.0.neg(value)
        } else {
            value
        }
    }
}

impl InField<'_, '_> {
    /// The catalogue bits a lowered form slice contributes to.
    pub fn slice_span(class: &IntegerClass, slice: SliceRead) -> Option<Range<u32>> {
        let view = class.views().get(slice.view)?;
        Self::view_span(slice, view.offset, view.kind.width(class.width()))
    }

    pub fn bigint_slice_span(class: &BigintClass, slice: SliceRead) -> Option<Range<u32>> {
        let view = class.views().get(slice.view)?;
        Self::view_span(slice, view.offset, view.width)
    }

    fn view_span(slice: SliceRead, offset: u32, view_width: u32) -> Option<Range<u32>> {
        let width = slice.mask.count_ones();
        let start = offset.checked_add(slice.lo)?;
        if width == 0
            || slice.mask != u64::MAX >> (64 - width)
            || slice.lo.checked_add(width)? > view_width
        {
            return None;
        }
        Some(start..start.checked_add(width)?)
    }
}

impl<'q> Lowering for InField<'_, 'q> {
    type Value = Residue<'q>;

    fn lift(&self, value: u64) -> Residue<'q> {
        self.0.from_u64(value)
    }

    fn add(&self, a: Residue<'q>, b: Residue<'q>) -> Residue<'q> {
        self.0.add(a, b)
    }

    fn neg(&self, value: Residue<'q>) -> Residue<'q> {
        self.0.neg(value)
    }
}

/// Every form of `class` with its batching coefficient, in claim order.
fn weighted_forms<'a, 'q>(
    equations: &'a [Equation],
    equation_slots: usize,
    lambdas: &'a [Residue<'q>],
) -> impl Iterator<Item = (&'a LinearForm, Residue<'q>)> + 'a {
    (0..equation_slots)
        .flat_map(|slot| Side::ALL.map(|side| (slot, side)))
        .filter_map(move |(slot, side)| {
            let form = equation_form(equations.get(slot)?, side)?;
            Some((form, *lambdas.get(claim_index(slot, side))?))
        })
}

/// `D_k`: for `t < 2^log_width`, `sum_f lambda_f` times form `f`'s
/// coefficient on logical bit `first_bit + t` of the rectangle's class. One
/// multiplication per form term; the rest is doubling.
pub fn rectangle_coefficients<'q>(
    fq: &ProofPrime<'q>,
    layout: &IntegerLayout,
    rectangle: &Rectangle,
    lambdas: &[Residue<'q>],
) -> Vec<Residue<'q>> {
    let mut table = vec![fq.zero(); 1 << rectangle.log_width];
    let mut add_slice = |bits: Range<u32>, coefficient, lambda| {
        let mut coefficient = recipe::weight(coefficient, lambda, |a, b| fq.mul(a, b));
        for bit in bits {
            let entry = bit
                .checked_sub(rectangle.first_bit)
                .and_then(|t| table.get_mut(t as usize));
            if let Some(entry) = entry {
                *entry = fq.add(*entry, coefficient);
            }
            coefficient = recipe::double(coefficient, |a, b| fq.add(a, b));
        }
    };
    let field = InField(fq);
    if let Some(block) = layout.blocks().get(rectangle.block) {
        match block.kind {
            ClassKind::M(opcode) => {
                let class = opcode.class();
                for (form, lambda) in
                    weighted_forms(class.equations(), layout.equation_slots(), lambdas)
                {
                    for (coefficient, slice) in form.lower(&field).slices {
                        if let Some(bits) = InField::slice_span(class, slice) {
                            add_slice(bits, coefficient, lambda);
                        }
                    }
                }
            }
            ClassKind::Bigint(class) => {
                for (form, lambda) in
                    weighted_forms(class.equations(), layout.equation_slots(), lambdas)
                {
                    for (coefficient, slice) in form.lower_wide(&field).slices {
                        if let Some(bits) = InField::bigint_slice_span(class, slice) {
                            add_slice(bits, coefficient, lambda);
                        }
                    }
                }
            }
        }
    }
    table
}

/// `sum_f lambda_f` times form `f`'s constant, for `block`'s class.
pub fn block_constant<'q>(
    fq: &ProofPrime<'q>,
    layout: &IntegerLayout,
    block: &Block,
    lambdas: &[Residue<'q>],
) -> Residue<'q> {
    weighted_constants(fq, block.kind.equations(), layout.equation_slots(), lambdas)
}

fn weighted_constants<'q>(
    fq: &ProofPrime<'q>,
    equations: &[Equation],
    equation_slots: usize,
    lambdas: &[Residue<'q>],
) -> Residue<'q> {
    let mut sum = fq.zero();
    for (form, lambda) in weighted_forms(equations, equation_slots, lambdas) {
        // Bigint constants have shifts spanning several limbs. Lift their
        // signed digits with the same radix reduction as the slice terms.
        let constant = constant_terms(form).fold(fq.zero(), |sum, term| {
            fq.add(sum, InField(fq).coefficient(term))
        });
        if !constant.is_zero() {
            sum = recipe::accumulate(
                sum,
                lambda,
                constant,
                |x, y| fq.mul(x, y),
                |x, y| fq.add(x, y),
            );
        }
    }
    sum
}

/// The forms of `kind` with a nonzero constant: the products
/// [`block_constant`] spends, one per such form.
pub(crate) fn constant_forms(kind: ClassKind) -> usize {
    kind.equations()
        .iter()
        .flat_map(|equation| {
            Side::ALL
                .into_iter()
                .filter_map(|side| equation_form(equation, side))
        })
        .filter(|form| has_constant(form))
        .count()
}

fn constant_terms(form: &LinearForm) -> impl Iterator<Item = &FormTerm> {
    form.terms()
        .iter()
        .filter(|term| term.operand == Operand::One)
}

// BigintClass::new emits the constant's base-2^32 modulus digits. M constants
// fit the same width. Signed columns keep cancellation exact across digits.
#[expect(
    clippy::expect_used,
    reason = "catalogue constant shifts are below the bigint port width"
)]
fn has_constant(form: &LinearForm) -> bool {
    const DIGITS: usize = BigintFlavour::WORDS * 2;
    let mut constants = constant_terms(form);
    let Some(first) = constants.next() else {
        return false;
    };
    let Some(second) = constants.next() else {
        return first.scale != 0;
    };
    let mut digits = [0i128; DIGITS];
    for term in [first, second].into_iter().chain(constants) {
        let column = (term.shift / u32::BITS) as usize;
        *digits.get_mut(column).expect("catalogue constant shift") +=
            i128::from(term.scale) << (term.shift % u32::BITS);
    }
    let mut carry = 0;
    for digit in digits {
        let sum = digit + carry;
        if sum as u32 != 0 {
            return true;
        }
        carry = sum >> u32::BITS;
    }
    carry != 0
}

/// `eq(point, index)`: the product of `point_i` or `1 - point_i` by bit `i`
/// of `index`, coordinate 0 lowest.
pub fn eq_at_index<'q>(fq: &ProofPrime<'q>, point: &[Residue<'q>], index: u64) -> Residue<'q> {
    point
        .iter()
        .enumerate()
        .map(|(bit, &p)| {
            if index >> bit & 1 == 1 {
                p
            } else {
                fq.sub(fq.one(), p)
            }
        })
        .reduce(|a, b| fq.mul(a, b))
        .unwrap_or_else(|| fq.one())
}

/// `eq(a, b) = prod_i (a_i b_i + (1 - a_i)(1 - b_i))` over equal-length points.
pub fn eq_points<'q>(fq: &ProofPrime<'q>, a: &[Residue<'q>], b: &[Residue<'q>]) -> Residue<'q> {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| {
            let xy = fq.mul(x, y);
            fq.add(fq.sub(fq.sub(fq.add(xy, xy), x), y), fq.one())
        })
        .reduce(|a, b| fq.mul(a, b))
        .unwrap_or_else(|| fq.one())
}

// keep: (c) The fixed-width planner counts the same constants as exact integer arithmetic.
#[cfg(test)]
#[test]
fn constant_counts_match_exact_catalogue_forms() {
    use crate::bitz::plan::IntegerClass;
    use binary_jolt_arith::integer::{InRing, MOpcode};

    let kinds = MOpcode::ALL.into_iter().map(ClassKind::M).chain(
        (0..BigintFlavour::COUNT)
            .filter_map(IntegerClass::bigint_arithmetic)
            .map(ClassKind::Bigint),
    );
    for kind in kinds {
        let exact = kind
            .equations()
            .iter()
            .flat_map(|equation| {
                Side::ALL
                    .into_iter()
                    .filter_map(|side| equation_form(equation, side))
            })
            .filter(|form| form.constant_term(&InRing::<BigInt>::default()) != BigInt::ZERO);
        assert_eq!(constant_forms(kind), exact.count(), "{kind:?}");
    }
}

// keep: (c) Signed field coefficients agree with integer reduction
#[cfg(test)]
#[test]
#[expect(clippy::unwrap_used, reason = "the fixed modulus is supported")]
fn wide_signed_coefficients_match_integer_reduction() {
    use binary_jolt_integer::with_modulus;

    let q = (1 << 118) - 5;
    let modulus = BigInt::from(q);
    with_modulus(q, |fq| {
        let field = InField(&fq);
        for scale in [i64::MIN, -3, 0, 1, i64::MAX] {
            for shift in [0, 64, 65, 127, 128, 191, 192, 255, 256, 511] {
                let term = FormTerm {
                    scale,
                    shift,
                    operand: Operand::One,
                };
                let exact = BigInt::from(scale) << shift;
                let canonical = ((exact % &modulus) + &modulus) % &modulus;
                assert_eq!(
                    BigInt::from(fq.to_canonical(field.coefficient(&term))),
                    canonical
                );
            }
        }
    })
    .unwrap();
}
