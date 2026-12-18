use crate::words::{INVMOD_N, INVMOD_P, MULMOD_N, MULMOD_P};
use crate::{Backend, Modulus, ONE, U256};
use core::{arch::asm, mem::MaybeUninit};

/// `mul` and `div` on the Xbigint instructions; `fma` stays the provided
/// software combination of `mul`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Precompile;

impl Backend for Precompile {
    fn mul(&mut self, modulus: Modulus, a: &U256, b: &U256) -> U256 {
        match modulus {
            Modulus::Base => mulmod_p(a, b),
            Modulus::Order => mulmod_n(a, b),
        }
    }

    fn div(&mut self, modulus: Modulus, a: &U256, b: &U256) -> U256 {
        let inverse = match modulus {
            Modulus::Base => invmod_p(b),
            Modulus::Order => invmod_n(b),
        };
        if *a == ONE {
            inverse
        } else {
            self.mul(modulus, a, &inverse)
        }
    }
}

/// `a·b mod P` for any `a, b < 2^256`.
#[inline]
pub fn mulmod_p(a: &U256, b: &U256) -> U256 {
    mulmod::<MULMOD_P>(a, b)
}

/// `a·b mod N` for any `a, b < 2^256`.
#[inline]
pub fn mulmod_n(a: &U256, b: &U256) -> U256 {
    mulmod::<MULMOD_N>(a, b)
}

/// `b⁻¹ mod P`. The tracer aborts the trace when `b ≡ 0 mod P`.
#[inline]
pub fn invmod_p(b: &U256) -> U256 {
    invmod::<INVMOD_P>(b)
}

/// `b⁻¹ mod N`. The tracer aborts the trace when `b ≡ 0 mod N`.
#[inline]
pub fn invmod_n(b: &U256) -> U256 {
    invmod::<INVMOD_N>(b)
}

#[inline]
pub(crate) fn mulmod<const WORD: u32>(a: &U256, b: &U256) -> U256 {
    let mut result = MaybeUninit::uninit();
    // SAFETY: MULMOD reads the two aligned inputs and writes every limb of result.
    unsafe {
        asm!(
            ".word {word}",
            word = const WORD,
            in("a0") a,
            in("a1") b,
            in("a2") result.as_mut_ptr(),
            options(nostack),
        );
        result.assume_init()
    }
}

#[inline]
pub(crate) fn invmod<const WORD: u32>(b: &U256) -> U256 {
    let mut result = MaybeUninit::uninit();
    // SAFETY: INVMOD reads the aligned input and writes every limb of result.
    // A zero divisor stops the trace before the result is read.
    unsafe {
        asm!(
            ".word {word}",
            word = const WORD,
            in("a0") b,
            in("a1") result.as_mut_ptr(),
            options(nostack),
        );
        result.assume_init()
    }
}
