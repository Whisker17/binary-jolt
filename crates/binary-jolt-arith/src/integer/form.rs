//! Integer linear forms and rank-one equations over logical bits.
//!
//! A form is a short list of terms `scale * 2^shift * U(view[lo..lo+len])`
//! plus constants, so a 64-bit word costs one term rather than 64
//! coefficients. This module owns the lowering of that data into any
//! arithmetic a [`Lowering`] supplies (the integers for residual checks and
//! bounds, a ring, the PIOP's field): per term a coefficient and the slice it
//! reads from packed view values ([`LinearForm::lower`]), or per logical bit
//! a coefficient ([`LinearForm::visit_bits`]).

use std::marker::PhantomData;
use std::ops::{Add, Mul, Neg, Sub};

use num_bigint::BigInt;

/// A commutative ring the forms evaluate in.
pub trait Ring: Clone + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> {
    fn from_u64(value: u64) -> Self;
}

impl Ring for BigInt {
    fn from_u64(value: u64) -> Self {
        Self::from(value)
    }
}

/// The arithmetic a form's coefficients lower into: a [`Ring`] through
/// [`InRing`], or one whose operations need a context, such as a field
/// under a lease.
pub trait Lowering {
    type Value: Clone;

    /// `value` as a value of this arithmetic.
    fn lift(&self, value: u64) -> Self::Value;

    fn add(&self, a: Self::Value, b: Self::Value) -> Self::Value;

    fn neg(&self, value: Self::Value) -> Self::Value;
}

/// A [`Ring`]'s own arithmetic.
#[derive(Clone, Copy, Debug)]
pub struct InRing<R>(PhantomData<R>);

impl<R> Default for InRing<R> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<R: Ring> Lowering for InRing<R> {
    type Value = R;

    fn lift(&self, value: u64) -> R {
        R::from_u64(value)
    }

    fn add(&self, a: R, b: R) -> R {
        a + b
    }

    fn neg(&self, value: R) -> R {
        R::from_u64(0) - value
    }
}

struct Exact;

impl Lowering for Exact {
    type Value = Option<i128>;

    fn lift(&self, value: u64) -> Self::Value {
        Some(i128::from(value))
    }

    fn add(&self, a: Self::Value, b: Self::Value) -> Self::Value {
        a?.checked_add(b?)
    }

    fn neg(&self, value: Self::Value) -> Self::Value {
        value?.checked_neg()
    }
}

/// The bits a slice term reads from its view's value, `value >> lo & mask`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SliceRead {
    pub view: usize,
    pub lo: u32,
    pub mask: u64,
}

impl SliceRead {
    #[inline]
    pub fn read(self, value: u64) -> u64 {
        value.checked_shr(self.lo).unwrap_or(0) & self.mask
    }
}

/// A form lowered into some arithmetic: per slice term, in term order, its
/// coefficient and the slice it reads; and the sum of the constants.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoweredForm<V> {
    pub slices: Vec<(V, SliceRead)>,
    pub constant: V,
}

impl<V: Clone> LoweredForm<V> {
    /// Evaluates the lowered form with the same arithmetic used to compile
    /// its coefficients. The reader returns an already masked slice, or
    /// `None` if the record lacks that slice.
    pub fn eval_with(
        &self,
        mut read: impl FnMut(SliceRead) -> Option<u64>,
        mut multiply_add: impl FnMut(V, &V, u64) -> V,
    ) -> Option<V> {
        self.slices
            .iter()
            .try_fold(self.constant.clone(), |sum, (coefficient, slice)| {
                Some(multiply_add(sum, coefficient, read(*slice)?))
            })
    }
}

/// What a term multiplies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Operand {
    /// `U(view[lo..lo+len]) = sum_(j<len) 2^j view[lo+j]`, with `len <= 64`.
    Slice {
        view: usize,
        lo: u32,
        len: u32,
    },
    One,
}

/// `scale * 2^shift * operand`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FormTerm {
    pub scale: i64,
    pub shift: u32,
    pub operand: Operand,
}

impl FormTerm {
    /// `scale * 2^shift`, by doubling.
    pub fn coefficient<L: Lowering>(&self, lowering: &L) -> L::Value {
        let mut value = lowering.lift(self.scale.unsigned_abs());
        for _ in 0..self.shift {
            value = lowering.add(value.clone(), value);
        }
        if self.scale < 0 {
            lowering.neg(value)
        } else {
            value
        }
    }
}

/// A fixed integer linear form in a record's logical bits.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct LinearForm {
    terms: Vec<FormTerm>,
}

impl LinearForm {
    pub fn terms(&self) -> &[FormTerm] {
        &self.terms
    }

    /// `U(view[lo..lo+len])`.
    pub(super) fn slice(view: usize, lo: u32, len: u32) -> Self {
        Self::term(1, 0, Operand::Slice { view, lo, len })
    }

    /// `scale * 2^shift`.
    pub(super) fn constant(scale: i64, shift: u32) -> Self {
        Self::term(scale, shift, Operand::One)
    }

    fn term(scale: i64, shift: u32, operand: Operand) -> Self {
        Self {
            terms: vec![FormTerm {
                scale,
                shift,
                operand,
            }],
        }
    }

    /// The form times `2^k`.
    pub(super) fn shl(mut self, k: u32) -> Self {
        for term in &mut self.terms {
            term.shift += k;
        }
        self
    }

    /// Multiplies a form of unit-scale terms by a constant with little-endian
    /// base-2^32 digits. Each digit fits the term format's signed scale.
    pub(super) fn scale_unit_terms(&self, digits: impl Iterator<Item = u32>) -> Self {
        let mut result = Self::default();
        for (shift, digit) in (0..).step_by(u32::BITS as usize).zip(digits) {
            if digit != 0 {
                result.terms.extend(self.terms.iter().map(|term| FormTerm {
                    scale: term.scale * i64::from(digit),
                    shift: term.shift + shift,
                    operand: term.operand,
                }));
            }
        }
        result
    }

    /// Per slice term its coefficient and slice, and the constant.
    pub fn lower<L: Lowering>(&self, lowering: &L) -> LoweredForm<L::Value> {
        let mut slices = Vec::with_capacity(self.terms.len());
        for term in &self.terms {
            if let Operand::Slice { view, lo, len } = term.operand {
                let mask = u64::MAX
                    .checked_shr(u64::BITS.saturating_sub(len))
                    .unwrap_or(0);
                slices.push((term.coefficient(lowering), SliceRead { view, lo, mask }));
            }
        }
        LoweredForm {
            slices,
            constant: self.constant_term(lowering),
        }
    }

    /// Lowers a wide form in the supplied arithmetic, such as the proof
    /// field modulo `q`. A wide coefficient may contribute several terms
    /// to one slice. Merge them before evaluation to read each limb once.
    pub fn lower_wide<L: Lowering>(&self, lowering: &L) -> LoweredForm<L::Value> {
        let LoweredForm { slices, constant } = self.lower(lowering);
        let mut merged: Vec<(L::Value, SliceRead)> = Vec::new();
        for (coefficient, slice) in slices {
            if let Some((previous, _)) = merged.iter_mut().find(|(_, read)| *read == slice) {
                *previous = lowering.add(previous.clone(), coefficient);
            } else {
                merged.push((coefficient, slice));
            }
        }
        LoweredForm {
            slices: merged,
            constant,
        }
    }

    /// Exact signed lowering whose absolute value stays below `2^126` for
    /// every input slice. Two such values can be subtracted without overflowing
    /// `i128`; device evaluators use the same bound with two signed limbs.
    pub fn lower_bounded(&self) -> Option<LoweredForm<i128>> {
        let lowered = self.lower(&Exact);
        let slices = lowered
            .slices
            .into_iter()
            .map(|(coefficient, slice)| Some((coefficient?, slice)))
            .collect::<Option<Vec<_>>>()?;
        let constant = lowered.constant?;
        let bound =
            slices
                .iter()
                .try_fold(constant.unsigned_abs(), |bound, &(coefficient, slice)| {
                    bound.checked_add(
                        coefficient
                            .unsigned_abs()
                            .checked_mul(u128::from(slice.mask))?,
                    )
                })?;
        (bound < 1 << 126).then_some(LoweredForm { slices, constant })
    }

    /// The sum of the constant terms.
    pub fn constant_term<L: Lowering>(&self, lowering: &L) -> L::Value {
        self.terms
            .iter()
            .filter(|term| term.operand == Operand::One)
            .fold(lowering.lift(0), |sum, term| {
                lowering.add(sum, term.coefficient(lowering))
            })
    }

    /// Calls `visit(bit, coefficient)` for every logical bit a slice term
    /// touches, in term order, unmerged. A term's coefficient `c` passes
    /// through `weight` once and doubles along the slice, so bit `k` of the
    /// slice gets `weight(c) 2^k`. `offsets[v]` is view `v`'s first logical
    /// bit; `None` when a term names a view past `offsets` or a bit past
    /// `u32`.
    pub fn visit_bits<L: Lowering>(
        &self,
        lowering: &L,
        offsets: &[u32],
        mut weight: impl FnMut(L::Value) -> L::Value,
        mut visit: impl FnMut(u32, L::Value),
    ) -> Option<()> {
        for term in &self.terms {
            let Operand::Slice { view, lo, len } = term.operand else {
                continue;
            };
            let first = offsets.get(view)?.checked_add(lo)?;
            let mut coefficient = weight(term.coefficient(lowering));
            for bit in first..first.checked_add(len)? {
                visit(bit, coefficient.clone());
                coefficient = lowering.add(coefficient.clone(), coefficient);
            }
        }
        Some(())
    }

    /// The form's coefficient on every logical bit it touches, merged and in
    /// increasing bit order, plus its constant. `offsets[v]` is view `v`'s
    /// first logical bit. This is the public coefficient table behind a
    /// linear-form endpoint.
    pub fn bit_coefficients<R: Ring>(&self, offsets: &[u32]) -> Option<BitCoefficients<R>> {
        let ring = InRing::default();
        let mut coefficients: Vec<(u32, R)> = Vec::new();
        self.visit_bits(
            &ring,
            offsets,
            |c| c,
            |bit, value| match coefficients.binary_search_by_key(&bit, |&(index, _)| index) {
                Ok(index) => {
                    if let Some((_, sum)) = coefficients.get_mut(index) {
                        *sum = sum.clone() + value;
                    }
                }
                Err(index) => coefficients.insert(index, (bit, value)),
            },
        )?;
        Some(BitCoefficients {
            coefficients,
            constant: self.constant_term(&ring),
        })
    }

    /// The form lowered into `R` once, for evaluation on many records.
    pub fn compile<R: Ring>(&self) -> CompiledForm<R> {
        CompiledForm(self.lower(&InRing::default()))
    }
}

impl Add for LinearForm {
    type Output = Self;

    fn add(mut self, other: Self) -> Self {
        self.terms.extend(other.terms);
        self
    }
}

impl Neg for LinearForm {
    type Output = Self;

    fn neg(mut self) -> Self {
        for term in &mut self.terms {
            term.scale = -term.scale;
        }
        self
    }
}

impl Sub for LinearForm {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        self + (-other)
    }
}

/// A form's merged per-logical-bit coefficients and constant.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BitCoefficients<R> {
    pub coefficients: Vec<(u32, R)>,
    pub constant: R,
}

/// A linear form with ring coefficients, evaluated on packed view values.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledForm<R>(LoweredForm<R>);

impl<R: Ring> CompiledForm<R> {
    /// The form on a Boolean record whose view `v` has value `values[v]`;
    /// `None` when a term names a view the record does not have.
    #[inline]
    pub fn eval(&self, values: &[u64]) -> Option<R> {
        self.0.eval_with(
            |slice| values.get(slice.view).map(|&value| slice.read(value)),
            |sum, coefficient, bits| sum + coefficient.clone() * R::from_u64(bits),
        )
    }
}

/// One product `left * right` of an equation.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Product {
    pub left: LinearForm,
    pub right: LinearForm,
}

/// `Delta = sum_t A_t B_t - C` with fixed integer linear forms.
/// A record satisfies the equation when `Delta = 0` over the integers.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Equation {
    pub products: Vec<Product>,
    pub rhs: LinearForm,
}

impl Equation {
    /// `left * right = rhs`.
    pub(super) fn rank_one(left: LinearForm, right: LinearForm, rhs: LinearForm) -> Self {
        Self {
            products: vec![Product { left, right }],
            rhs,
        }
    }

    /// The equation's degree in the logical bits.
    pub fn degree(&self) -> u32 {
        if self.products.is_empty() {
            1
        } else {
            2
        }
    }

    pub(super) fn forms(&self) -> impl Iterator<Item = &LinearForm> {
        self.products
            .iter()
            .flat_map(|product| [&product.left, &product.right])
            .chain(std::iter::once(&self.rhs))
    }

    pub fn compile<R: Ring>(&self) -> CompiledEquation<R> {
        CompiledEquation {
            products: self
                .products
                .iter()
                .map(|product| (product.left.compile(), product.right.compile()))
                .collect(),
            rhs: self.rhs.compile(),
        }
    }
}

/// An equation with ring coefficients.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledEquation<R> {
    products: Vec<(CompiledForm<R>, CompiledForm<R>)>,
    rhs: CompiledForm<R>,
}

impl<R: Ring> CompiledEquation<R> {
    /// `Delta` on a Boolean record's packed view values.
    #[inline]
    pub fn residual(&self, values: &[u64]) -> Option<R> {
        let mut sum = R::from_u64(0);
        for (left, right) in &self.products {
            sum = sum + left.eval(values)? * right.eval(values)?;
        }
        Some(sum - self.rhs.eval(values)?)
    }
}

#[cfg(test)]
mod bounded_tests {
    use super::{LinearForm, Operand};

    // keep: (e) bound checker rejects endpoint and overflow values
    #[test]
    fn exact_bound_rejects_limit_and_overflow_for_either_sign() {
        for sign in [-1, 1] {
            assert!(LinearForm::constant(sign, 125).lower_bounded().is_some());
            assert!(LinearForm::constant(sign, 126).lower_bounded().is_none());
            assert!(LinearForm::constant(sign, 128).lower_bounded().is_none());
            let below = LinearForm::term(
                sign,
                62,
                Operand::Slice {
                    view: 0,
                    lo: 0,
                    len: 64,
                },
            );
            let above = LinearForm::term(
                sign,
                63,
                Operand::Slice {
                    view: 0,
                    lo: 0,
                    len: 64,
                },
            );
            assert!(below.lower_bounded().is_some());
            assert!(above.lower_bounded().is_none());
        }
    }
}
