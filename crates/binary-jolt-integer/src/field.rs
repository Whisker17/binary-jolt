//! Arithmetic modulo a runtime odd modulus q in `[2^64, 2^128)`.
//!
//! [`Modulus::new`] checks q and precomputes its Montgomery constants. A
//! `Modulus` is a plain value that can be stored and compared outside any
//! closure. [`Modulus::with_proof_prime`] opens a branded [`ProofPrime<'q>`]
//! for it, whose elements are [`Residue<'q>`]: an integer modulo q, held as the
//! Montgomery representation `x * 2^128 mod q` in 16 bytes, with canonical lift
//! [`ProofPrime::to_canonical`]. When q is the proof's sampled prime, a
//! `Residue<'q>` is an element of the BitZ field F_q. All arithmetic goes through
//! `ProofPrime` methods, since an element does not carry its modulus.
//!
//! # Which operations need q prime
//!
//! Construction checks only that q is odd and at least [`MIN_MODULUS`]; it does
//! not test primality, which is the prime sampler's job. A `ProofPrime` is
//! therefore prime only when its modulus came from that sampler. Encoding,
//! reduction, addition, subtraction, negation, multiplication, squaring,
//! sums of products and exponentiation are exact ring operations in Z/qZ for
//! every such q. [`ProofPrime::inverse`] and [`ProofPrime::batch_inverse`]
//! succeed exactly on units of Z/qZ: when q is prime that is every nonzero
//! element, and when q is composite they return [`InversionError::NonUnit`] for
//! a nonzero element that shares a factor with q. Field semantics (F_q is a
//! field, so every nonzero element inverts and Schwartz-Zippel applies) hold
//! only when q is prime.
//!
//! # Branding
//!
//! Each `with_proof_prime` call introduces a fresh invariant lifetime `'q`, and
//! [`ProofPrime<'q>`] accepts only [`Residue<'q>`], so using a residue under
//! another `ProofPrime` is a compile error, even between two for the same
//! modulus. A runtime modulus id per element would catch the same misuse only
//! at run time, would grow each element to 32 bytes on targets that align
//! `u128` to 16 bytes, and would add a compare and branch to every binary
//! operation; the brand costs nothing at run time and keeps the element at 16
//! bytes. Its cost is ergonomic: residues and the structures holding them carry
//! `'q` and cannot leave the closure except through their canonical encoding.
//!
//! ```
//! use binary_jolt_integer::Modulus;
//!
//! let modulus = Modulus::new((1u128 << 116) + 33).unwrap();
//! let product = modulus.with_proof_prime(|fq| {
//!     let a = fq.from_u64(6);
//!     let b = fq.from_u64(7);
//!     fq.to_canonical(fq.mul(a, b))
//! });
//! assert_eq!(product, 42);
//! ```
//!
//! Mixing residues of two `ProofPrime`s does not compile:
//!
//! ```compile_fail
//! use binary_jolt_integer::Modulus;
//!
//! let p = Modulus::new((1u128 << 116) + 33).unwrap();
//! let q = Modulus::new((1u128 << 118) + 25).unwrap();
//! p.with_proof_prime(|fq_p| {
//!     q.with_proof_prime(|fq_q| {
//!         let x = fq_p.one();
//!         let y = fq_q.one();
//!         let _sum = fq_p.add(x, y);
//!     });
//! });
//! ```
//!
//! A residue cannot escape its closure either:
//!
//! ```compile_fail
//! use binary_jolt_integer::Modulus;
//!
//! let p = Modulus::new((1u128 << 116) + 33).unwrap();
//! let escaped = p.with_proof_prime(|fq| fq.one());
//! ```
//!
//! # Timing
//!
//! Additions and Montgomery reduction end in a data-dependent conditional
//! subtraction; exponentiation and inversion run in time that depends on their
//! inputs. None of this is constant-time; see the crate documentation.

use crate::montgomery;
use crate::montgomery::{Columns, Wide};
use crate::sample::{sample_below, BitSource, SampleError};
use allocative::Allocative;
use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::marker::PhantomData;
use thiserror::Error;

mod accumulator;
mod algebra;
mod lazy;
mod lease;
#[cfg(feature = "mul-count")]
pub mod mul_count;
pub mod recipe;
mod sum;

pub use accumulator::ResidueAccumulator;
pub use algebra::FoldCtx;
pub use lazy::{
    CanonicalReduction, GenericReduction, LazyKernel, LazyOps, LazyResidue, ProthReduction,
    Reduction, LAZY_MODULUS_BOUND,
};
pub use lease::LeaseError;
#[cfg(not(target_os = "zkvm"))]
pub use lease::LeasePool;
pub use sum::{ProductSum, ResidueSum};

/// Smallest supported modulus.
///
/// With q at least 2^64 the high limb of q is nonzero, so q fills both
/// Montgomery limbs, every `u64` is a canonical residue, and a wide integer
/// reduces in 128-bit chunks without a separate single-limb path. The BitZ
/// prime intervals lie in `[2^114, 2^119)`.
pub const MIN_MODULUS: u128 = 1 << 64;

/// Invariant in `'q`: the brand neither shrinks nor grows, so two brands unify
/// only when they are the same lifetime.
type Brand<'q> = PhantomData<fn(&'q ()) -> &'q ()>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum ModulusError {
    #[error("modulus {modulus} is even")]
    Even { modulus: u128 },
    #[error("modulus {modulus} is below the minimum 2^64")]
    BelowMinimum { modulus: u128 },
    #[error("invalid Montgomery radix witness for modulus {modulus}")]
    RadixWitness { modulus: u128 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum EncodingError {
    #[error("residue {value} is not below the modulus")]
    NotCanonical { value: u128 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum InversionError {
    #[error("zero has no inverse")]
    Zero,
    #[error("batch entry {index} is zero")]
    ZeroEntry { index: usize },
    #[error("element shares a factor with the composite modulus")]
    NonUnit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
#[error("sum of products over slices of different lengths {lhs} and {rhs}")]
pub struct LengthMismatch {
    pub lhs: usize,
    pub rhs: usize,
}

/// A checked odd modulus in `[MIN_MODULUS, 2^128)` with its Montgomery
/// constants (R = 2^128).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Modulus {
    q: u128,
    /// `-q^{-1} mod 2^64`.
    neg_q_inv: u64,
    /// `R mod q`, the Montgomery form of 1.
    r: u128,
    /// `R^2 mod q`; multiplying by it converts any `u128` into Montgomery form.
    r2: u128,
}

impl Modulus {
    /// Checks the supplied quotient of `2^128 / q` and its squared radix.
    pub fn from_radix_witness(q: u128, quotient: u128, r2: u128) -> Result<Self, ModulusError> {
        Self::check_value(q)?;
        let r = q
            .checked_mul(quotient)
            .filter(|&product| product != 0)
            .map(u128::wrapping_neg)
            .filter(|&r| r < q)
            .ok_or(ModulusError::RadixWitness { modulus: q })?;
        let neg_q_inv = montgomery::neg_inverse_mod_2_64(q as u64);
        if r2 >= q || montgomery::mul(r2, 1, q, neg_q_inv) != r {
            return Err(ModulusError::RadixWitness { modulus: q });
        }
        Ok(Self {
            q,
            neg_q_inv,
            r,
            r2,
        })
    }

    /// Exports the squared radix for a checked transport witness.
    pub fn squared_radix(&self) -> u128 {
        self.r2
    }

    /// Checks q and precomputes its constants. Every odd value in
    /// `[MIN_MODULUS, 2^128)` is supported. Primality is not checked.
    pub fn new(q: u128) -> Result<Self, ModulusError> {
        Self::check_value(q)?;
        // The sampler and Modulus::new both require q >= 2^64, so at most 63
        // shifts remain after subtracting the largest representable shifted q from 2^128.
        let shifts = q.leading_zeros();
        let mut divisor = q << shifts;
        let mut r = divisor.wrapping_neg();
        for _ in 0..shifts {
            divisor >>= 1;
            if r >= divisor {
                r -= divisor;
            }
        }
        let neg_q_inv = montgomery::neg_inverse_mod_2_64(q as u64);
        // In Montgomery form, doubling 1 and squaring seven times encodes 2^128.
        let mut r2 = montgomery::add(r, r, q);
        for _ in 0..7 {
            r2 = montgomery::square(r2, q, neg_q_inv);
        }
        Ok(Self {
            q,
            neg_q_inv,
            r,
            r2,
        })
    }

    fn check_value(q: u128) -> Result<(), ModulusError> {
        if q & 1 == 0 {
            return Err(ModulusError::Even { modulus: q });
        }
        if q < MIN_MODULUS {
            return Err(ModulusError::BelowMinimum { modulus: q });
        }
        Ok(())
    }

    /// The modulus q.
    pub fn value(&self) -> u128 {
        self.q
    }

    /// The bit length of q, in `65..=128`.
    pub fn bits(&self) -> u32 {
        self.q.bit_width()
    }

    /// Whether q is a Proth-form `k * 2^64 + 1`, which takes the cheaper
    /// reduction step of [`ProthReduction`].
    pub fn is_proth(&self) -> bool {
        self.q as u64 == 1
    }

    /// Runs `f` with a freshly branded [`ProofPrime`] for this modulus.
    pub fn with_proof_prime<R>(&self, f: impl for<'q> FnOnce(ProofPrime<'q>) -> R) -> R {
        f(ProofPrime {
            modulus: *self,
            brand: PhantomData,
        })
    }
}

/// Checks `q` and runs `f` with a freshly branded [`ProofPrime`] for it.
pub fn with_modulus<R>(
    q: u128,
    f: impl for<'q> FnOnce(ProofPrime<'q>) -> R,
) -> Result<R, ModulusError> {
    Ok(Modulus::new(q)?.with_proof_prime(f))
}

/// The modulus of one proof with its Montgomery constants, under brand `'q`.
/// Every operation on [`Residue<'q>`] is a method here.
#[derive(Clone, Copy, Debug)]
pub struct ProofPrime<'q> {
    modulus: Modulus,
    brand: Brand<'q>,
}

/// An integer modulo the [`ProofPrime<'q>`]'s q, stored in Montgomery form. Equal
/// elements have equal representations, so the derived equality and hash
/// agree with equality in Z/qZ.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Allocative)]
pub struct Residue<'q> {
    montgomery: u128,
    brand: Brand<'q>,
}

const _: () = assert!(std::mem::size_of::<Residue<'static>>() == 16);

impl Residue<'_> {
    #[inline]
    pub fn is_zero(self) -> bool {
        self.montgomery == 0
    }
}

impl Debug for Residue<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        write!(f, "Residue(montgomery = {:#034x})", self.montgomery)
    }
}

impl<'q> ProofPrime<'q> {
    #[inline]
    fn residue(montgomery: u128) -> Residue<'q> {
        Residue {
            montgomery,
            brand: PhantomData,
        }
    }

    /// The residue whose Montgomery form is `montgomery`; the caller keeps
    /// it below q.
    #[inline]
    pub(crate) fn from_montgomery(montgomery: u128) -> Residue<'q> {
        Self::residue(montgomery)
    }

    #[inline]
    fn montgomery_mul(&self, a: u128, b: u128) -> u128 {
        montgomery::mul(a, b, self.modulus.q, self.modulus.neg_q_inv)
    }

    pub fn modulus(&self) -> &Modulus {
        &self.modulus
    }

    #[inline]
    pub fn zero(&self) -> Residue<'q> {
        Self::residue(0)
    }

    #[inline]
    pub fn one(&self) -> Residue<'q> {
        Self::residue(self.modulus.r)
    }

    /// Every `u64` is below q, so this never reduces.
    #[inline]
    pub fn from_u64(&self, value: u64) -> Residue<'q> {
        self.reduce_u128(value as u128)
    }

    /// Decodes a canonical residue, rejecting `value >= q`.
    pub fn from_canonical(&self, value: u128) -> Result<Residue<'q>, EncodingError> {
        if value >= self.modulus.q {
            return Err(EncodingError::NotCanonical { value });
        }
        Ok(self.reduce_u128(value))
    }

    /// The canonical residue in `[0, q)`.
    #[inline]
    pub fn to_canonical(&self, a: Residue<'q>) -> u128 {
        self.montgomery_mul(a.montgomery, 1)
    }

    /// Returns `value * factor mod q` in canonical form for every `u128` value.
    #[inline]
    pub fn mul_integer_to_canonical(&self, value: u128, factor: Residue<'q>) -> u128 {
        #[cfg(feature = "mul-count")]
        mul_count::record();
        // The Montgomery factor is below q, so the product is below q * 2^128.
        self.montgomery_mul(value, factor.montgomery)
    }

    /// Decodes 16 little-endian bytes as a canonical residue, rejecting
    /// encodings of values `>= q`.
    pub fn from_le_bytes(&self, bytes: [u8; 16]) -> Result<Residue<'q>, EncodingError> {
        self.from_canonical(u128::from_le_bytes(bytes))
    }

    /// The canonical residue as 16 little-endian bytes.
    pub fn to_le_bytes(&self, a: Residue<'q>) -> [u8; 16] {
        self.to_canonical(a).to_le_bytes()
    }

    /// `value mod q` for any `u128`.
    #[inline]
    pub fn reduce_u128(&self, value: u128) -> Residue<'q> {
        // value < 2^128 and r2 < q keep the product below q * 2^128.
        Self::residue(self.montgomery_mul(value, self.modulus.r2))
    }

    /// Reduces the little-endian integer `sum_i limbs[i] * 2^(64 i)` modulo q.
    /// Any length is accepted; the empty slice is zero.
    pub fn reduce_le_limbs(&self, limbs: &[u64]) -> Residue<'q> {
        limbs.chunks(2).rev().fold(self.zero(), |acc, chunk| {
            let low = chunk.first().copied().unwrap_or(0) as u128;
            let high = chunk.get(1).copied().unwrap_or(0) as u128;
            self.shift_in_chunk(acc, (high << 64) | low)
        })
    }

    /// Reduces the little-endian integer encoded by `bytes` modulo q. Any
    /// length is accepted; the empty slice is zero.
    pub fn reduce_le_bytes(&self, bytes: &[u8]) -> Residue<'q> {
        bytes.chunks(16).rev().fold(self.zero(), |acc, chunk| {
            let chunk_value = chunk
                .iter()
                .rev()
                .fold(0u128, |value, &byte| (value << 8) | byte as u128);
            self.shift_in_chunk(acc, chunk_value)
        })
    }

    /// Horner step `acc * 2^128 + chunk`. In Montgomery form `acc * R` maps to
    /// `mont(acc) * R`, which is one Montgomery product with `R^2`.
    fn shift_in_chunk(&self, acc: Residue<'q>, chunk: u128) -> Residue<'q> {
        let shifted = Self::residue(self.montgomery_mul(acc.montgomery, self.modulus.r2));
        self.add(shifted, self.reduce_u128(chunk))
    }

    /// Draws a uniform element by rejection sampling `[0, q)` from `source`
    /// (see [`sample_below`]); the result has no modular-reduction bias.
    pub fn sample<S: BitSource + ?Sized>(
        &self,
        source: &mut S,
    ) -> Result<Residue<'q>, SampleError> {
        Ok(self.reduce_u128(sample_below(source, self.modulus.q)?))
    }

    #[inline]
    pub fn add(&self, a: Residue<'q>, b: Residue<'q>) -> Residue<'q> {
        Self::residue(montgomery::add(a.montgomery, b.montgomery, self.modulus.q))
    }

    #[inline]
    pub fn sub(&self, a: Residue<'q>, b: Residue<'q>) -> Residue<'q> {
        Self::residue(montgomery::sub(a.montgomery, b.montgomery, self.modulus.q))
    }

    #[inline]
    pub fn neg(&self, a: Residue<'q>) -> Residue<'q> {
        Self::residue(montgomery::sub(0, a.montgomery, self.modulus.q))
    }

    /// `a / 2`, by a shift and an add: the Montgomery form is linear and q is
    /// odd.
    #[inline]
    pub fn halve(&self, a: Residue<'q>) -> Residue<'q> {
        Self::residue(montgomery::half(a.montgomery, self.modulus.q))
    }

    #[inline]
    pub fn mul(&self, a: Residue<'q>, b: Residue<'q>) -> Residue<'q> {
        #[cfg(feature = "mul-count")]
        mul_count::record();
        Self::residue(self.montgomery_mul(a.montgomery, b.montgomery))
    }

    #[inline]
    pub fn square(&self, a: Residue<'q>) -> Residue<'q> {
        #[cfg(feature = "mul-count")]
        mul_count::record();
        Self::residue(montgomery::square(
            a.montgomery,
            self.modulus.q,
            self.modulus.neg_q_inv,
        ))
    }

    /// `sum_i lhs[i] * rhs[i]`, the inner product of a sumcheck round.
    ///
    /// Accumulates the exact 256-bit products of the Montgomery
    /// representations in unpropagated columns and reduces once at the end,
    /// so each term costs one 2x2-limb product and no carry chain. A slice of
    /// 16-byte residues has fewer than `2^59` entries, well within the
    /// columns' `2^62`-term capacity. An empty input sums to zero.
    pub fn sum_of_products(
        &self,
        lhs: &[Residue<'q>],
        rhs: &[Residue<'q>],
    ) -> Result<Residue<'q>, LengthMismatch> {
        if lhs.len() != rhs.len() {
            return Err(LengthMismatch {
                lhs: lhs.len(),
                rhs: rhs.len(),
            });
        }
        let mut columns = Columns::default();
        for (a, b) in lhs.iter().zip(rhs) {
            columns.add_product(a.montgomery, b.montgomery);
        }
        Ok(self.reduce_products(columns.normalize()))
    }

    /// The residue `S R^-2` for an exact sum `S` of products of two
    /// Montgomery forms: `(a R)(b R) R^-2 = a b`. Its Montgomery form is
    /// `S R^-1 mod q`.
    #[inline]
    pub(crate) fn reduce_products(&self, sum: Wide) -> Residue<'q> {
        let Modulus {
            q,
            neg_q_inv,
            r,
            r2,
        } = self.modulus;
        Self::residue(sum.redc(q, neg_q_inv, r, r2))
    }

    /// The residue `S R^-1` for an exact sum `S` of Montgomery forms times
    /// integers: `(a R) n R^-1 = a n`. Its Montgomery form is `S mod q`, one
    /// Montgomery product with `R^2` after [`Self::reduce_products`].
    #[inline]
    pub(crate) fn reduce_scaled(&self, sum: Wide) -> Residue<'q> {
        let products = self.reduce_products(sum);
        Self::residue(self.montgomery_mul(products.montgomery, self.modulus.r2))
    }

    /// Multiplicative inverse by the binary extended Euclidean algorithm on
    /// the canonical residue. Variable-time. Fails on zero, and on a nonzero
    /// non-unit when q is composite.
    pub fn inverse(&self, a: Residue<'q>) -> Result<Residue<'q>, InversionError> {
        if a.is_zero() {
            return Err(InversionError::Zero);
        }
        let inverse = montgomery::invert(self.to_canonical(a), self.modulus.q)
            .ok_or(InversionError::NonUnit)?;
        Ok(self.reduce_u128(inverse))
    }

    /// Inverts every entry in place with one inversion and `3 (n - 1)`
    /// multiplications (Montgomery's trick). Allocates `n - 1` prefix products.
    /// On error the slice is unchanged: a zero entry reports the first zero's
    /// index; a composite q with a nonzero non-unit entry reports
    /// [`InversionError::NonUnit`] without an index.
    pub fn batch_inverse(&self, values: &mut [Residue<'q>]) -> Result<(), InversionError> {
        if let Some(index) = values.iter().position(|value| value.is_zero()) {
            return Err(InversionError::ZeroEntry { index });
        }
        let Some((first, rest)) = values.split_first_mut() else {
            return Ok(());
        };
        // prefixes[i] = values[0] * ... * values[i], for i < n - 1.
        let mut prefixes = Vec::with_capacity(rest.len());
        let mut product = *first;
        for &value in rest.iter() {
            prefixes.push(product);
            product = self.mul(product, value);
        }
        // No entry is zero, so the product fails to invert only when some
        // entry shares a factor with q. Under a composite q the product of
        // nonzero non-units can itself be zero, which `inverse` reports as
        // `Zero`; both failures mean a non-unit entry.
        let mut inverse = self.inverse(product).map_err(|_| InversionError::NonUnit)?;
        for (value, &prefix) in rest.iter_mut().zip(prefixes.iter()).rev() {
            let original = *value;
            *value = self.mul(inverse, prefix);
            inverse = self.mul(inverse, original);
        }
        *first = inverse;
        Ok(())
    }
}
