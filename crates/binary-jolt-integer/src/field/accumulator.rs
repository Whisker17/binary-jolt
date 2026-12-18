//! jolt-algebra's deferred-reduction accumulator for [`Residue<'q>`].
//!
//! Each operand type lands in the slot that keeps its product exact without
//! knowing q, and [`Accumulator::reduce`] reduces the three slots once under
//! the thread's lease:
//!
//! - `products`: field times field, as unpropagated columns of the 256-bit
//!   products of two Montgomery forms;
//! - `scaled`: plain adds, `bool` masks and `u128` scalars, as columns of a
//!   Montgomery form times an integer;
//! - `signed`: `u8`, `u64`, `i64` and signed-`u64` scalars, as one wrapping
//!   256-bit two's-complement sum, cheaper per term than a column product.
//!
//! The accumulator has no q, so a negative scalar cannot become a residue
//! negation here; kernels that hold a [`ProofPrime`] negate the residue
//! instead (see `ResidueSum`). Each slot holds at most `2^62` terms.

use jolt_field::Accumulator;

use super::lease::prime;
use super::{Brand, Columns, Residue};
use crate::montgomery::SignedSum;

#[derive(Clone, Copy, Debug, Default)]
pub struct ResidueAccumulator<'q> {
    products: Columns,
    scaled: Columns,
    signed: SignedSum,
    brand: Brand<'q>,
}

impl<'q> Accumulator for ResidueAccumulator<'q> {
    type Element = Residue<'q>;

    #[inline]
    fn add(&mut self, value: Residue<'q>) {
        self.scaled.add(value.montgomery);
    }

    fn merge(&mut self, other: Self) {
        self.products.merge(other.products);
        self.scaled.merge(other.scaled);
        self.signed.merge(other.signed);
    }

    fn reduce(self) -> Residue<'q> {
        let fq = prime();
        let products = fq.reduce_products(self.products.normalize());
        let scaled = fq.reduce_scaled(self.scaled.normalize());
        let (negative, magnitude) = self.signed.magnitude();
        let signed = fq.reduce_scaled(magnitude);
        let signed = if negative { fq.neg(signed) } else { signed };
        fq.add(fq.add(products, scaled), signed)
    }

    #[inline]
    fn fmadd(&mut self, a: Residue<'q>, b: Residue<'q>) {
        self.products.add_product(a.montgomery, b.montgomery);
    }

    #[inline]
    fn fmadd_u8(&mut self, a: Residue<'q>, b: u8) {
        self.signed.add_signed(a.montgomery, u64::from(b), false);
    }

    #[inline]
    fn fmadd_u64(&mut self, a: Residue<'q>, b: u64) {
        self.signed.add_signed(a.montgomery, b, false);
    }

    #[inline]
    fn fmadd_u128(&mut self, a: Residue<'q>, b: u128) {
        self.scaled.add_product(a.montgomery, b);
    }

    #[inline]
    fn fmadd_i64(&mut self, a: Residue<'q>, b: i64) {
        self.signed.add_i64(a.montgomery, b);
    }

    #[inline]
    fn fmadd_signed_u64(&mut self, a: Residue<'q>, magnitude: u64, is_positive: bool) {
        self.signed
            .add_signed(a.montgomery, magnitude, !is_positive);
    }

    #[inline]
    fn fmadd_bool(&mut self, a: Residue<'q>, b: bool) {
        self.scaled.add_masked(a.montgomery, b);
    }
}
