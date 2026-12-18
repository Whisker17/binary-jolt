//! Binary polynomial-basis algebra used by the opening, independent of its schedule.

use crate::field;
use jolt_field::{CanonicalEncoding, Field, WithAccumulator, F128, F8};

/// The production field has canonical raw polynomial coefficients in 16 bytes.
pub type OpeningElement = F128;

/// Characteristic-two field with its own polynomial basis, never a tower embedding.
/// The width controls domain rank and the field-specific packed-bit bridge.
pub trait OpeningField: Field + CanonicalEncoding + WithAccumulator {
    const BINARY_BITS: usize;

    fn from_raw_bits(value: u128) -> Self;
    fn raw_bits(self) -> u128;

    /// Accumulates one product in the field.
    #[inline]
    fn add_product(self, left: Self, right: Self) -> Self {
        self + left * right
    }

    /// Advances a Horner recurrence by one coefficient.
    #[inline]
    fn horner_step(self, factor: Self, addend: Self) -> Self {
        self * factor + addend
    }

    fn butterfly(top: &mut [Self], bot: &mut [Self], twiddle: Self) {
        for (a, b) in top.iter_mut().zip(bot) {
            *a += twiddle * *b;
            *b += *a;
        }
    }

    fn transpose_butterfly(top: &mut [Self], bot: &mut [Self], twiddle: Self) {
        for (a, b) in top.iter_mut().zip(bot) {
            *a += *b;
            *b += twiddle * *a;
        }
    }

    #[expect(
        clippy::indexing_slicing,
        reason = "i is below len/2, so both adjacent inputs and the earlier output are in bounds"
    )]
    fn fold_adjacent(data: &mut [Self], challenge: Self) {
        for i in 0..data.len() / 2 {
            let a = data[2 * i];
            let b = data[2 * i + 1];
            data[i] = a + challenge * (a + b);
        }
    }
}

impl OpeningField for F128 {
    const BINARY_BITS: usize = 128;

    fn from_raw_bits(value: u128) -> Self {
        Self::from_raw(value)
    }
    fn raw_bits(self) -> u128 {
        self.to_raw()
    }

    #[inline]
    fn add_product(self, left: Self, right: Self) -> Self {
        field::add_product(self, left, right)
    }

    #[inline]
    fn horner_step(self, factor: Self, addend: Self) -> Self {
        field::horner_step(self, factor, addend)
    }

    fn butterfly(top: &mut [Self], bot: &mut [Self], twiddle: Self) {
        Self::butterfly_assign(top, bot, twiddle);
    }
    fn transpose_butterfly(top: &mut [Self], bot: &mut [Self], twiddle: Self) {
        Self::transpose_butterfly_assign(top, bot, twiddle);
    }
    fn fold_adjacent(data: &mut [Self], challenge: Self) {
        Self::fold_adjacent_assign(data, challenge);
    }
}

/// Reduced-width algebra for protocol conformance tests: the AES polynomial field.
impl OpeningField for F8 {
    const BINARY_BITS: usize = 8;
    fn from_raw_bits(value: u128) -> Self {
        Self::from_raw(value as u8)
    }
    fn raw_bits(self) -> u128 {
        u128::from(self.to_raw())
    }
}

/// Injects all 128 packed bits into the production polynomial basis.
#[inline]
pub fn pack(low: u64, high: u64) -> OpeningElement {
    OpeningElement::from_raw(u128::from(low) | (u128::from(high) << 64))
}
