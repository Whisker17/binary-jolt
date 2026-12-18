//! P-256 (secp256r1) ECDSA verification for RISC-V guests.
//!
//! The double-scalar product walks two width-5 wNAF expansions in affine
//! coordinates. With `INVMOD` a single instruction, the inverse of each affine
//! step costs less than the extra products of projective coordinates. [`Backend`]
//! exposes the modular operations, so one implementation runs on RV64IM
//! software arithmetic ([`Software`]) or on the Xbigint `MULMOD` and `INVMOD`
//! instructions of prime slots 2 and 3 ([`Native`] on RISC-V with the
//! `xbigint` feature).

mod curve;

use crate::arithmetic::{add_mod, canonical, lt, mul_wide, reduce, sub4, sub_mod};
use crate::{Modulus, Signature, ONE, U256, ZERO};
use curve::Affine;

/// The P-256 base field prime `2^256 − 2^224 + 2^192 + 2^96 − 1`.
pub const P: U256 = U256([
    0xffff_ffff_ffff_ffff,
    0x0000_0000_ffff_ffff,
    0x0000_0000_0000_0000,
    0xffff_ffff_0000_0001,
]);
/// The P-256 group order.
pub const N: U256 = U256([
    0xf3b9_cac2_fc63_2551,
    0xbce6_faad_a717_9e84,
    0xffff_ffff_ffff_ffff,
    0xffff_ffff_0000_0000,
]);
/// `2^256 − P`.
const P_COMPLEMENT: [u64; 4] = [
    0x0000_0000_0000_0001,
    0xffff_ffff_0000_0000,
    0xffff_ffff_ffff_ffff,
    0x0000_0000_ffff_fffe,
];
/// `2^256 − N`.
const N_COMPLEMENT: [u64; 4] = [
    0x0c46_353d_039c_daaf,
    0x4319_0552_58e8_617b,
    0x0000_0000_0000_0000,
    0x0000_0000_ffff_ffff,
];
/// The coefficient `b` of `y² = x³ − 3x + b`.
const B: U256 = U256([
    0x3bce_3c3e_27d2_604b,
    0x651d_06b0_cc53_b0f6,
    0xb3eb_bd55_7698_86bc,
    0x5ac6_35d8_aa3a_93e7,
]);
const THREE: U256 = U256([3, 0, 0, 0]);

/// The Xbigint source words for the P-256 moduli (prime slots 2 and 3), with
/// the operands of [`crate::words`].
pub mod words {
    use crate::words::word;

    /// `MULMOD` modulo [`P`](super::P).
    pub const MULMOD_P: u32 = word(2, false);
    /// `INVMOD` modulo [`P`](super::P).
    pub const INVMOD_P: u32 = word(2, true);
    /// `MULMOD` modulo [`N`](super::N).
    pub const MULMOD_N: u32 = word(3, false);
    /// `INVMOD` modulo [`N`](super::N).
    pub const INVMOD_N: u32 = word(3, true);
}

/// The modular operations of verification. Every result is below the modulus
/// and every input may be any value below `2^256`.
pub trait Backend {
    /// `a·b mod m`.
    fn mul(&mut self, modulus: Modulus, a: &U256, b: &U256) -> U256;

    /// `b⁻¹ mod m` for `b ≢ 0 mod m`. The provided method computes `b^(m−2)`
    /// by square-and-multiply over `mul`.
    fn inv(&mut self, modulus: Modulus, b: &U256) -> U256 {
        let m = match modulus {
            Modulus::Base => &P,
            Modulus::Order => &N,
        };
        let exponent = sub4(m, &U256([2, 0, 0, 0])).0;
        let mut power = ONE;
        for bit in (0..256).rev() {
            power = self.mul(modulus, &power, &power);
            if (exponent[bit / 64] >> (bit % 64)) & 1 == 1 {
                power = self.mul(modulus, &power, b);
            }
        }
        power
    }
}

/// Schoolbook 4×4 limb products with a folding reduction modulo each
/// `2^256 − c`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Software;

impl Backend for Software {
    fn mul(&mut self, modulus: Modulus, a: &U256, b: &U256) -> U256 {
        let wide = mul_wide(a, b);
        match modulus {
            Modulus::Base => reduce(wide, &P_COMPLEMENT, &P),
            Modulus::Order => reduce(wide, &N_COMPLEMENT, &N),
        }
    }
}

/// `mul` and `inv` on the Xbigint instructions.
#[cfg(all(target_arch = "riscv64", feature = "xbigint"))]
#[derive(Clone, Copy, Debug, Default)]
pub struct Precompile;

#[cfg(all(target_arch = "riscv64", feature = "xbigint"))]
impl Backend for Precompile {
    #[inline(always)]
    fn mul(&mut self, modulus: Modulus, a: &U256, b: &U256) -> U256 {
        use crate::xbigint::mulmod;
        use words::{MULMOD_N, MULMOD_P};
        match modulus {
            Modulus::Base => mulmod::<MULMOD_P>(a, b),
            Modulus::Order => mulmod::<MULMOD_N>(a, b),
        }
    }

    /// The tracer aborts the trace when `b ≡ 0 mod m`.
    #[inline(always)]
    fn inv(&mut self, modulus: Modulus, b: &U256) -> U256 {
        use crate::xbigint::invmod;
        use words::{INVMOD_N, INVMOD_P};
        match modulus {
            Modulus::Base => invmod::<INVMOD_P>(b),
            Modulus::Order => invmod::<INVMOD_N>(b),
        }
    }
}

/// The modular backend of this build: the Xbigint instructions on RISC-V with
/// the `xbigint` feature.
#[cfg(all(target_arch = "riscv64", feature = "xbigint"))]
pub type Native = Precompile;
/// The modular backend of this build: RV64IM software arithmetic, since the
/// `xbigint` feature is off or the target is not RISC-V.
#[cfg(not(all(target_arch = "riscv64", feature = "xbigint")))]
pub type Native = Software;

/// Whether `(r, s)` is an ECDSA signature of the hash `z` under the public
/// key `(x, y)`; `v` is ignored. Rejects `r` or `s` outside `[1, N)`, a key
/// coordinate at least `P`, a key off the curve, and `u1·G + u2·Q = ∞` for
/// `u1 = z/s`, `u2 = r/s`. Accepts high `s`, and any hash below `2^256`,
/// which counts modulo `N`. No `inv` operand is zero: `s ∈ [1, N)`, and the
/// group law inverts only nonzero values.
pub fn verify<B: Backend>(backend: &mut B, key: &[U256; 2], signature: &Signature) -> bool {
    let Signature { z, r, s, .. } = *signature;
    let [x, y] = *key;
    if r == ZERO || !lt(&r, &N) || s == ZERO || !lt(&s, &N) || !lt(&x, &P) || !lt(&y, &P) {
        return false;
    }
    let x2 = backend.mul(Modulus::Base, &x, &x);
    let alpha = add_mod(
        &backend.mul(Modulus::Base, &sub_mod(&x2, &THREE, &P), &x),
        &B,
        &P,
    );
    if backend.mul(Modulus::Base, &y, &y) != alpha {
        return false;
    }

    let s_inv = backend.inv(Modulus::Order, &s);
    let u1 = backend.mul(Modulus::Order, &z, &s_inv);
    let u2 = backend.mul(Modulus::Order, &r, &s_inv);
    curve::double_mul(backend, &u1, &u2, &Affine { x, y })
        .is_some_and(|sum| canonical(&sum.x, &N) == r)
}
