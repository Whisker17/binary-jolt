//! jolt-algebra and jolt-transcript traits for [`Residue<'q>`], so the
//! workspace polynomial and sumcheck code runs over the per-proof prime.
//!
//! Every impl that needs q reads the thread's lease (`lease.rs`) and panics
//! outside one. `Zero` and `Default` need no q, since zero is 0 in
//! Montgomery form. Hot kernels hold a [`ProofPrime`] or a [`FoldCtx`] and
//! never read the lease per element.

use std::fmt::{Display, Formatter, Result as FmtResult};
use std::iter::{Product, Sum};
use std::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use jolt_field::{AdditiveGroup, Field, Fold, Ring, WithAccumulator};
use jolt_transcript::{Encoding, RuntimePrimeChallenge, RUNTIME_PRIME_WIDE_BYTES};
use num_traits::{One, Zero};
use rand_core::RngCore;

use super::lease::{leased, prime};
use super::{ProofPrime, Residue, ResidueAccumulator, ResidueSum};

impl Default for Residue<'_> {
    fn default() -> Self {
        Self::zero()
    }
}

impl Zero for Residue<'_> {
    #[inline]
    fn zero() -> Self {
        ProofPrime::from_montgomery(0)
    }

    #[inline]
    fn is_zero(&self) -> bool {
        self.montgomery == 0
    }
}

impl One for Residue<'_> {
    #[inline]
    fn one() -> Self {
        prime().one()
    }
}

/// The canonical residue in decimal.
impl Display for Residue<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        write!(f, "{}", prime().to_canonical(*self))
    }
}

macro_rules! binary_op {
    ($op:ident, $method:ident, $assign:ident, $assign_method:ident) => {
        impl<'q> $op for Residue<'q> {
            type Output = Self;

            #[inline]
            fn $method(self, rhs: Self) -> Self {
                prime().$method(self, rhs)
            }
        }

        impl<'q, 'a> $op<&'a Residue<'q>> for Residue<'q> {
            type Output = Self;

            #[inline]
            fn $method(self, rhs: &'a Self) -> Self {
                prime().$method(self, *rhs)
            }
        }

        impl<'q> $assign for Residue<'q> {
            #[inline]
            fn $assign_method(&mut self, rhs: Self) {
                *self = prime().$method(*self, rhs);
            }
        }
    };
}

binary_op!(Add, add, AddAssign, add_assign);
binary_op!(Sub, sub, SubAssign, sub_assign);
binary_op!(Mul, mul, MulAssign, mul_assign);

impl Neg for Residue<'_> {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        prime().neg(self)
    }
}

impl Sum for Residue<'_> {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        let mut sum = ResidueSum::default();
        iter.for_each(|value| sum.add(value));
        sum.reduce(&prime())
    }
}

impl<'q, 'a> Sum<&'a Residue<'q>> for Residue<'q> {
    fn sum<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
        iter.copied().sum()
    }
}

impl Product for Residue<'_> {
    fn product<I: Iterator<Item = Self>>(iter: I) -> Self {
        let fq = prime();
        iter.fold(fq.one(), |acc, value| fq.mul(acc, value))
    }
}

impl<'q, 'a> Product<&'a Residue<'q>> for Residue<'q> {
    fn product<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
        iter.copied().product()
    }
}

impl AdditiveGroup for Residue<'_> {}

impl Ring for Residue<'_> {
    #[inline]
    fn from_u64(v: u64) -> Self {
        prime().from_u64(v)
    }

    fn from_i64(v: i64) -> Self {
        let fq = prime();
        let magnitude = fq.from_u64(v.unsigned_abs());
        if v < 0 {
            fq.neg(magnitude)
        } else {
            magnitude
        }
    }

    fn from_u128(v: u128) -> Self {
        prime().reduce_u128(v)
    }

    fn from_i128(v: i128) -> Self {
        let fq = prime();
        let magnitude = fq.reduce_u128(v.unsigned_abs());
        if v < 0 {
            fq.neg(magnitude)
        } else {
            magnitude
        }
    }
}

impl Field for Residue<'_> {
    /// `None` for zero, and for a nonzero non-unit when the leased q is
    /// composite.
    fn inverse(&self) -> Option<Self> {
        prime().inverse(*self).ok()
    }

    /// Draws `ceil(bits(q) / 8)` bytes per candidate, clears the bits above
    /// q's bit length, and rejects candidates `>= q`.
    fn random<R: RngCore>(rng: &mut R) -> Self {
        let fq = prime();
        let q = fq.modulus.q;
        let bits = fq.modulus.bits();
        let mask = u128::MAX >> (128 - bits);
        let width = bits.div_ceil(8) as usize;
        loop {
            let mut bytes = [0u8; 16];
            let (candidate_bytes, _) = bytes.split_at_mut(width);
            rng.fill_bytes(candidate_bytes);
            let candidate = u128::from_le_bytes(bytes) & mask;
            if candidate < q {
                return fq.reduce_u128(candidate);
            }
        }
    }
}

impl<'q> WithAccumulator for Residue<'q> {
    type SumAccumulator = ResidueAccumulator<'q>;
    type Accumulator = ResidueAccumulator<'q>;
    type SmallScalarAccumulator = ResidueAccumulator<'q>;
    type SignedProductAccumulator = ResidueAccumulator<'q>;
}

/// Bind context: the challenge and the modulus, read from the lease once per
/// bind so the per-pair loop never touches it.
#[derive(Clone, Copy, Debug)]
pub struct FoldCtx<'q> {
    fq: ProofPrime<'q>,
    r: Residue<'q>,
}

impl<'q> Fold for Residue<'q> {
    type Ctx = FoldCtx<'q>;

    fn precompute(r: Self) -> FoldCtx<'q> {
        FoldCtx { fq: prime(), r }
    }

    #[inline]
    fn fold_one(ctx: &FoldCtx<'q>, even: Self, odd: Self) -> Self {
        let fq = &ctx.fq;
        fq.add(even, fq.mul(ctx.r, fq.sub(odd, even)))
    }
}

/// The canonical residue as 16 little-endian bytes.
impl Encoding for Residue<'_> {
    fn encode(&self) -> impl AsRef<[u8]> {
        prime().to_le_bytes(*self)
    }
}

impl RuntimePrimeChallenge for Residue<'_> {
    /// The leased q, or 0 outside a lease, which prices the challenge set as
    /// one element so every proof-of-work check fails closed.
    fn modulus() -> u128 {
        leased().map_or(0, |modulus| modulus.q)
    }

    fn from_le_bytes_wide(bytes: &[u8; RUNTIME_PRIME_WIDE_BYTES]) -> Self {
        prime().reduce_le_bytes(bytes)
    }
}
