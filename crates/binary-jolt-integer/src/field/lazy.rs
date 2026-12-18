//! Lazy-reduction kernels: Montgomery products without the final
//! subtraction, on values kept in `[0, 2q)`.
//!
//! A [`LazyResidue`] is not canonical, so it has no `Eq`; kernels that own
//! their buffers use it across sumcheck rounds and convert back with
//! [`LazyOps::canonical`]. Every lazy value stays below the kernel's bound
//! `B` (`2q` when `q < 2^126`, else `q`), so a product of two of them is below
//! `B^2 <= 4 q^2 < q * 2^128`, which Montgomery reduction requires.
//!
//! [`ProofPrime::run_lazy`] chooses the reduction once per call (Proth,
//! generic lazy, or canonical for `q >= 2^126`) and monomorphizes the kernel
//! for it, so no per-element branch on the modulus shape remains.

use std::marker::PhantomData;

use self::sealed::Sealed;
use super::{montgomery, recipe, Brand, Modulus, ProofPrime, Residue};

/// Moduli below this bound run the lazy reductions; at or above it, `4q`
/// overflows 128 bits and kernels fall back to canonical arithmetic.
pub const LAZY_MODULUS_BOUND: u128 = 1 << 126;

/// A residue in Montgomery form, below the kernel bound `B` of its
/// [`LazyOps`]. Equal residues may have different representations.
#[derive(Clone, Copy, Debug)]
pub struct LazyResidue<'q> {
    montgomery: u128,
    brand: Brand<'q>,
}

impl LazyResidue<'_> {
    #[inline(always)]
    fn new(montgomery: u128) -> Self {
        Self {
            montgomery,
            brand: PhantomData,
        }
    }

    #[inline(always)]
    pub(crate) fn montgomery(self) -> u128 {
        self.montgomery
    }
}

impl<'q> From<Residue<'q>> for LazyResidue<'q> {
    #[inline(always)]
    fn from(value: Residue<'q>) -> Self {
        Self::new(value.montgomery)
    }
}

mod sealed {
    pub trait Sealed {
        fn square(self, value: u128) -> u128;
    }
}

/// One Montgomery reduction strategy, fixed for a whole kernel call.
pub trait Reduction: Copy + Send + Sync + Sealed {
    /// Whether results stay in `[0, 2q)` (true) or are canonical (false).
    const LAZY: bool;

    /// `a * b * 2^-128 mod q`, below `2q` when [`Self::LAZY`], else below q.
    fn mul(self, a: u128, b: u128) -> u128;
}

/// Lazy reduction for a Proth modulus `k * 2^64 + 1` below
/// [`LAZY_MODULUS_BOUND`].
#[derive(Clone, Copy, Debug)]
pub struct ProthReduction {
    q_high: u64,
}

/// Lazy reduction for any modulus below [`LAZY_MODULUS_BOUND`].
#[derive(Clone, Copy, Debug)]
pub struct GenericReduction {
    q: u128,
    neg_q_inv: u64,
}

/// Canonical reduction, for moduli at or above [`LAZY_MODULUS_BOUND`].
#[derive(Clone, Copy, Debug)]
pub struct CanonicalReduction {
    q: u128,
    neg_q_inv: u64,
}

impl Sealed for ProthReduction {
    #[inline(always)]
    fn square(self, value: u128) -> u128 {
        montgomery::square_lazy_proth(value, self.q_high)
    }
}

impl Sealed for GenericReduction {
    #[inline(always)]
    fn square(self, value: u128) -> u128 {
        montgomery::square_lazy(value, self.q, self.neg_q_inv)
    }
}

impl Sealed for CanonicalReduction {
    #[inline(always)]
    fn square(self, value: u128) -> u128 {
        montgomery::square(value, self.q, self.neg_q_inv)
    }
}

impl Reduction for ProthReduction {
    const LAZY: bool = true;

    #[inline(always)]
    fn mul(self, a: u128, b: u128) -> u128 {
        montgomery::mul_lazy_proth(a, b, self.q_high)
    }
}

impl Reduction for GenericReduction {
    const LAZY: bool = true;

    #[inline(always)]
    fn mul(self, a: u128, b: u128) -> u128 {
        montgomery::mul_lazy(a, b, self.q, self.neg_q_inv)
    }
}

impl Reduction for CanonicalReduction {
    const LAZY: bool = false;

    #[inline(always)]
    fn mul(self, a: u128, b: u128) -> u128 {
        montgomery::mul(a, b, self.q, self.neg_q_inv)
    }
}

/// Element operations on [`LazyResidue`]s under one [`Reduction`].
#[derive(Clone, Copy, Debug)]
pub struct LazyOps<'q, K> {
    reduction: K,
    q: u128,
    /// The kernel bound `B`: `2q` for a lazy reduction, else q.
    bound: u128,
    brand: Brand<'q>,
}

impl<'q, K: Reduction> LazyOps<'q, K> {
    #[inline(always)]
    pub fn mul(&self, a: LazyResidue<'q>, b: LazyResidue<'q>) -> LazyResidue<'q> {
        LazyResidue::new(self.reduction.mul(a.montgomery, b.montgomery))
    }

    #[inline(always)]
    fn square(&self, value: LazyResidue<'q>) -> LazyResidue<'q> {
        LazyResidue::new(self.reduction.square(value.montgomery))
    }

    /// `a * n * 2^-128` for any integer `n < 2^128`: one reduction instead of
    /// converting `n` first. A caller that wants `a * n` passes `a * 2^128`,
    /// for example a table pre-scaled once by [`ProofPrime::radix`].
    #[inline(always)]
    pub fn mul_unscaled(&self, a: LazyResidue<'q>, n: u128) -> LazyResidue<'q> {
        // Montgomery reduction needs a * n < q * 2^128, which an operand
        // below 2q can break, so a lazy operand is first brought below q.
        let a = if K::LAZY {
            self.reduce_below_q(a.montgomery)
        } else {
            a.montgomery
        };
        LazyResidue::new(self.reduction.mul(a, n))
    }

    #[inline(always)]
    fn reduce_below_q(&self, a: u128) -> u128 {
        if a >= self.q {
            a - self.q
        } else {
            a
        }
    }

    /// The canonical path's bound q can exceed `2^127`, so the sum and the
    /// difference wrap and correct, as [`montgomery::add`] and
    /// [`montgomery::sub`] do; below the lazy bound they never wrap.
    #[inline(always)]
    pub fn add(&self, a: LazyResidue<'q>, b: LazyResidue<'q>) -> LazyResidue<'q> {
        let (sum, overflow) = a.montgomery.overflowing_add(b.montgomery);
        LazyResidue::new(if overflow || sum >= self.bound {
            sum.wrapping_sub(self.bound)
        } else {
            sum
        })
    }

    #[inline(always)]
    pub fn sub(&self, a: LazyResidue<'q>, b: LazyResidue<'q>) -> LazyResidue<'q> {
        LazyResidue::new(if a.montgomery >= b.montgomery {
            a.montgomery - b.montgomery
        } else {
            a.montgomery
                .wrapping_sub(b.montgomery)
                .wrapping_add(self.bound)
        })
    }

    /// `-a`, or `a` itself when `negate` is false, without a branch. A zero
    /// input stays 0 rather than becoming the representative `B`, which would
    /// break the `[0, B)` range.
    #[inline(always)]
    pub fn neg_if(&self, a: LazyResidue<'q>, negate: bool) -> LazyResidue<'q> {
        let mask = 0u128.wrapping_sub(u128::from(negate && a.montgomery != 0));
        LazyResidue::new(a.montgomery ^ (mask & (a.montgomery ^ (self.bound - a.montgomery))))
    }

    /// `even + r * (odd - even)`.
    #[inline(always)]
    pub fn fold(
        &self,
        r: LazyResidue<'q>,
        even: LazyResidue<'q>,
        odd: LazyResidue<'q>,
    ) -> LazyResidue<'q> {
        recipe::affine(
            even,
            odd,
            r,
            |a, b| self.add(a, b),
            |a, b| self.sub(a, b),
            |a, b| self.mul(a, b),
        )
    }

    /// The canonical residue equal to `a`.
    #[inline(always)]
    pub fn canonical(&self, a: LazyResidue<'q>) -> Residue<'q> {
        ProofPrime::from_montgomery(self.reduce_below_q(a.montgomery))
    }

    /// Binds the lowest variable of a multilinear table in place:
    /// `evals[i] = evals[2i] + r (evals[2i+1] - evals[2i])`, a missing odd
    /// entry being zero. The table halves, rounding up.
    pub fn bind(&self, evals: &mut Vec<LazyResidue<'q>>, r: Residue<'q>) {
        let r = LazyResidue::from(r);
        let zero = LazyResidue::new(0);
        let half = evals.len().div_ceil(2);
        for i in 0..half {
            let even = evals.get(2 * i).copied().unwrap_or(zero);
            let odd = evals.get(2 * i + 1).copied().unwrap_or(zero);
            if let Some(slot) = evals.get_mut(i) {
                *slot = self.fold(r, even, odd);
            }
        }
        evals.truncate(half);
    }
}

/// A kernel generic over the [`Reduction`] that [`ProofPrime::run_lazy`]
/// selects for the modulus.
pub trait LazyKernel<'q> {
    type Output;

    fn run<K: Reduction>(self, ops: LazyOps<'q, K>) -> Self::Output;
}

struct Power<'q> {
    base: Residue<'q>,
    exponent: u128,
}

impl Power<'_> {
    const WINDOW: u32 = 4;

    /// The odd digit and the width of the first window. The top bit of
    /// `pending` is set, and its unconsumed bits are left aligned.
    #[inline]
    fn first_window(pending: u128) -> (usize, u32) {
        let nibble = (pending >> (u128::BITS - Self::WINDOW)) as u32;
        let zeros = nibble.trailing_zeros();
        ((nibble >> zeros) as usize, Self::WINDOW - zeros)
    }
}

impl<'q> LazyKernel<'q> for Power<'q> {
    type Output = Residue<'q>;

    fn run<K: Reduction>(self, ops: LazyOps<'q, K>) -> Self::Output {
        let square = |value| {
            #[cfg(feature = "mul-count")]
            super::mul_count::record();
            ops.square(value)
        };
        let mul = |a, b| {
            #[cfg(feature = "mul-count")]
            super::mul_count::record();
            ops.mul(a, b)
        };
        let base = LazyResidue::from(self.base);
        let entries = (self.exponent.min((1 << Self::WINDOW) - 1) as usize).div_ceil(2);
        let base_squared = if entries > 1 { square(base) } else { base };
        let mut odd_power = base;
        let table: [_; 1 << (Power::WINDOW - 1)] = std::array::from_fn(|index| {
            if index > 0 && index < entries {
                odd_power = mul(odd_power, base_squared);
            }
            odd_power
        });

        let leading = self.exponent.leading_zeros();
        let mut pending = self.exponent << leading;
        let (digit, width) = Self::first_window(pending);
        let mut acc = table.get(digit / 2).copied().unwrap_or(base);
        pending <<= width;
        let mut remaining = u128::BITS - leading - width;
        while remaining != 0 {
            if pending >> (u128::BITS - 1) == 0 {
                acc = square(acc);
                pending <<= 1;
                remaining -= 1;
            } else {
                let (digit, width) = Self::first_window(pending);
                let odd_power = table.get(digit / 2).copied().unwrap_or(base);
                acc = mul((0..width).fold(acc, |value, _| square(value)), odd_power);
                pending <<= width;
                remaining -= width;
            }
        }
        ops.canonical(acc)
    }
}

impl<'q> ProofPrime<'q> {
    /// `base^exponent`, with `x^0 = 1` for every x including zero.
    ///
    /// A left-to-right sliding window uses the odd powers through `base^15`.
    /// The scan starts from the first window's table entry and spends one
    /// squaring per remaining bit and one product per remaining nonzero
    /// window. Below [`LAZY_MODULUS_BOUND`] the table and accumulator stay
    /// below `2q`, with normalization at the return to [`Residue`].
    pub fn pow(&self, base: Residue<'q>, exponent: u128) -> Residue<'q> {
        if exponent == 0 {
            return self.one();
        }
        self.run_lazy(Power { base, exponent })
    }

    /// Runs `kernel` with the reduction for this modulus: Proth or generic
    /// lazy below [`LAZY_MODULUS_BOUND`], canonical above it.
    pub fn run_lazy<T: LazyKernel<'q>>(&self, kernel: T) -> T::Output {
        let Modulus { q, neg_q_inv, .. } = self.modulus;
        if q >= LAZY_MODULUS_BOUND {
            kernel.run(self.lazy_ops(CanonicalReduction { q, neg_q_inv }, q))
        } else if self.modulus.is_proth() {
            let q_high = (q >> 64) as u64;
            kernel.run(self.lazy_ops(ProthReduction { q_high }, 2 * q))
        } else {
            kernel.run(self.lazy_ops(GenericReduction { q, neg_q_inv }, 2 * q))
        }
    }

    fn lazy_ops<K: Reduction>(&self, reduction: K, bound: u128) -> LazyOps<'q, K> {
        LazyOps {
            reduction,
            q: self.modulus.q,
            bound,
            brand: PhantomData,
        }
    }

    /// The residue `2^128 mod q` (Montgomery radix R): multiplying a table by
    /// it once lets [`LazyOps::mul_unscaled`] return exact products.
    pub fn radix(&self) -> Residue<'q> {
        Self::from_montgomery(self.modulus.r2)
    }
}
