#![cfg_attr(not(test), no_std)]
//! secp256k1 ECDSA public-key recovery and verification for RISC-V guests,
//! and P-256 ECDSA verification in [`p256`].
//!
//! The secp256k1 double-scalar product uses a GLV split and four width-5 wNAF
//! expansions. `Backend` exposes the modular operations, so one implementation
//! runs on RV64IM software arithmetic ([`Software`]) or on the Xbigint `MULMOD`
//! and `INVMOD` instructions ([`Native`] on RISC-V with the `xbigint` feature).
//! The instruction encoding is not a stable ABI; guests call this library.

mod arithmetic;
mod curve;
pub mod p256;
mod sec1;
mod verify;
#[cfg(all(target_arch = "riscv64", feature = "xbigint"))]
mod xbigint;

use arithmetic::{
    add4, add_mod, canonical, lt, mul_wide, reduce, sub_mod, N_COMPLEMENT, P_COMPLEMENT,
};
pub use arithmetic::{N, ONE, P, U256, ZERO};
use curve::{Affine, Ctx};
pub use sec1::{recover_sec1, verify_sec1};
pub use verify::verify;
#[cfg(all(target_arch = "riscv64", feature = "xbigint"))]
pub use xbigint::{invmod_n, invmod_p, mulmod_n, mulmod_p, Precompile};

/// The modular backend of this build: the Xbigint instructions on RISC-V with
/// the `xbigint` feature.
#[cfg(all(target_arch = "riscv64", feature = "xbigint"))]
pub type Native = Precompile;
/// The modular backend of this build: RV64IM software arithmetic, since the
/// `xbigint` feature is off or the target is not RISC-V.
#[cfg(not(all(target_arch = "riscv64", feature = "xbigint")))]
pub type Native = Software;

/// The Xbigint source words for the secp256k1 moduli (prime slots 0 and 1).
/// `MULMOD` takes operand pointers in `a0` and `a1` and the result pointer in
/// `a2`; `INVMOD` takes the operand pointer in `a0` and the result pointer in
/// `a1`. Every pointer is 32-byte aligned.
pub mod words {
    use binary_jolt_xbigint::BigintFlavour;

    /// `MULMOD` modulo [`P`](crate::P).
    pub const MULMOD_P: u32 = word(0, false);
    /// `INVMOD` modulo [`P`](crate::P).
    pub const INVMOD_P: u32 = word(0, true);
    /// `MULMOD` modulo [`N`](crate::N).
    pub const MULMOD_N: u32 = word(1, false);
    /// `INVMOD` modulo [`N`](crate::N).
    pub const INVMOD_N: u32 = word(1, true);

    #[expect(
        clippy::unwrap_used,
        reason = "constant evaluation fails the build for an unassigned slot"
    )]
    pub(crate) const fn word(slot: usize, inverse: bool) -> u32 {
        BigintFlavour::from_slot(slot, inverse).unwrap().word()
    }
}

const N_MINUS_2: U256 = U256([N.0[0] - 2, N.0[1], N.0[2], N.0[3]]);
const SEVEN: U256 = U256([7, 0, 0, 0]);

/// The modulus of an operation: the curve's base field prime or its group
/// order, [`P`] and [`N`] for secp256k1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Modulus {
    /// The base field prime.
    Base,
    /// The group order.
    Order,
}

impl Modulus {
    fn value(self) -> &'static U256 {
        match self {
            Self::Base => &P,
            Self::Order => &N,
        }
    }
}

/// The sign of an `fma` term.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sign {
    Plus,
    Minus,
}

/// The three modular operation classes. Every result is below the modulus and
/// every input may be any value below `2^256`. The provided `div` and `fma` are
/// the RV64IM implementations over `mul`.
pub trait Backend {
    /// `a·b mod p` (class `mul`).
    fn mul(&mut self, modulus: Modulus, a: &U256, b: &U256) -> U256;

    /// `a·b⁻¹ mod p` (class `div`) for `b ≢ 0 mod p`, as `a·b^(p−2)`. Not
    /// inlined, so that a trace can attribute its cycles.
    #[inline(never)]
    fn div(&mut self, modulus: Modulus, a: &U256, b: &U256) -> U256 {
        let inverse = match modulus {
            Modulus::Base => base_inverse(self, b),
            Modulus::Order => power(self, Modulus::Order, b, &N_MINUS_2),
        };
        if *a == ONE {
            inverse
        } else {
            self.mul(modulus, a, &inverse)
        }
    }

    /// `x0·y0 + s1·x1·y1 + s2·z mod p` (class `fma`) for
    /// `[x0, y0, x1, y1, z]` and `[s1, s2]`. Zero terms and unit factors cost
    /// no product, so a fused step costs the products of its software form.
    /// Not inlined, so that a trace can attribute its cycles.
    #[inline(never)]
    fn fma(&mut self, modulus: Modulus, signs: [Sign; 2], operands: [&U256; 5]) -> U256 {
        let [x0, y0, x1, y1, z] = operands;
        let m = modulus.value();
        let mut sum = term(self, modulus, x0, y0).unwrap_or(ZERO);
        let terms = [
            (signs[0], term(self, modulus, x1, y1)),
            (signs[1], (*z != ZERO).then(|| canonical(z, m))),
        ];
        for (sign, value) in terms {
            if let Some(value) = value {
                sum = match sign {
                    Sign::Plus => {
                        self.observe(Event::Add(modulus));
                        add_mod(&sum, &value, m)
                    }
                    Sign::Minus => {
                        self.observe(Event::Sub(modulus));
                        sub_mod(&sum, &value, m)
                    }
                };
            }
        }
        sum
    }

    /// Measurement hook for every software operation and phase change.
    /// Guests keep the empty default, which compiles to nothing.
    #[inline(always)]
    fn observe(&mut self, _event: Event) {}
}

/// A software operation or the start of a phase, reported to [`Backend::observe`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    Add(Modulus),
    /// A subtraction or a negation.
    Sub(Modulus),
    /// A multiple by 3 or 4, computed by shifts and one fold of the bits
    /// above `2^256`.
    Scale(Modulus),
    Phase(Phase),
}

/// The phases of one recovery or verification, in order. Verification has
/// no `Lift` or `Sqrt`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// `x³ + 7` from `r`.
    Lift,
    /// The square root `(x³ + 7)^((P+1)/4)` and its check.
    Sqrt,
    /// The scalar inverse: `r⁻¹ mod N` in recovery, `s⁻¹ mod N` in
    /// verification.
    ScalarInverse,
    /// The scalars and their GLV splits: `u1 = −z/r`, `u2 = s/r` in
    /// recovery, `u1 = z/s`, `u2 = r/s` in verification.
    Split,
    /// The odd multiples of the second point (`R` in recovery, the public
    /// key `Q` in verification) and the endomorphism images of both tables.
    Tables,
    /// The interleaved doublings and additions.
    Ladder,
    /// `Z⁻¹` of the result.
    FieldInverse,
    /// The affine coordinates of the result: both `X/Z²` and `Y/Z³` in
    /// recovery, only `X/Z²` in verification.
    Normalize,
}

/// Schoolbook 4×4 limb products with a folding reduction specialised to each
/// modulus `2^256 − c`. Not inlined, so that a trace can attribute its cycles.
#[derive(Clone, Copy, Debug, Default)]
pub struct Software;

impl Backend for Software {
    #[inline(never)]
    fn mul(&mut self, modulus: Modulus, a: &U256, b: &U256) -> U256 {
        let wide = mul_wide(a, b);
        match modulus {
            Modulus::Base => reduce(wide, &P_COMPLEMENT, &P),
            Modulus::Order => reduce(wide, &N_COMPLEMENT, &N),
        }
    }
}

/// `x·y` for the software `fma`, or `None` for a zero factor.
fn term<B: Backend + ?Sized>(
    backend: &mut B,
    modulus: Modulus,
    x: &U256,
    y: &U256,
) -> Option<U256> {
    let m = modulus.value();
    if *x == ZERO || *y == ZERO {
        None
    } else if *x == ONE {
        Some(canonical(y, m))
    } else if *y == ONE {
        Some(canonical(x, m))
    } else {
        Some(backend.mul(modulus, x, y))
    }
}

/// `a^(2^count)·b mod P`.
pub(crate) fn square_times<B: Backend + ?Sized>(
    backend: &mut B,
    a: &U256,
    count: usize,
    b: &U256,
) -> U256 {
    let mut a = *a;
    for _ in 0..count {
        a = backend.mul(Modulus::Base, &a, &a);
    }
    backend.mul(Modulus::Base, &a, b)
}

/// libsecp256k1's addition chain to `a^(2^2−1)`, `a^(2^22−1)` and
/// `a^(2^223−1)`, the blocks of ones in `P − 2` and `(P + 1)/4`.
pub(crate) fn chain<B: Backend + ?Sized>(backend: &mut B, a: &U256) -> [U256; 3] {
    let x2 = square_times(backend, a, 1, a);
    let x3 = square_times(backend, &x2, 1, a);
    let x6 = square_times(backend, &x3, 3, &x3);
    let x9 = square_times(backend, &x6, 3, &x3);
    let x11 = square_times(backend, &x9, 2, &x2);
    let x22 = square_times(backend, &x11, 11, &x11);
    let x44 = square_times(backend, &x22, 22, &x22);
    let x88 = square_times(backend, &x44, 44, &x44);
    let x176 = square_times(backend, &x88, 88, &x88);
    let x220 = square_times(backend, &x176, 44, &x44);
    let x223 = square_times(backend, &x220, 3, &x3);
    [x2, x22, x223]
}

/// `a^(P−2) mod P`, which is `a⁻¹` for `a ≢ 0`.
fn base_inverse<B: Backend + ?Sized>(backend: &mut B, a: &U256) -> U256 {
    let [x2, x22, x223] = chain(backend, a);
    let t = square_times(backend, &x223, 23, &x22);
    let t = square_times(backend, &t, 5, a);
    let t = square_times(backend, &t, 3, &x2);
    square_times(backend, &t, 2, a)
}

/// `a^e mod m` with a fixed 4-bit window.
fn power<B: Backend + ?Sized>(backend: &mut B, modulus: Modulus, a: &U256, e: &U256) -> U256 {
    let mut table = [ONE; 16];
    table[1] = *a;
    for i in 2..16 {
        table[i] = backend.mul(modulus, &table[i - 1], a);
    }
    let mut result = ONE;
    let mut started = false;
    for nibble in (0..64).rev() {
        if started {
            for _ in 0..4 {
                result = backend.mul(modulus, &result, &result);
            }
        }
        let window = ((e[nibble / 16] >> (4 * (nibble % 16))) & 15) as usize;
        if window != 0 {
            result = if started {
                backend.mul(modulus, &result, &table[window])
            } else {
                table[window]
            };
            started = true;
        }
    }
    result
}

/// An ECDSA signature over a 32-byte message hash, as integers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Signature {
    /// The message hash, read as a big-endian integer; it may exceed `N`.
    pub z: U256,
    pub r: U256,
    pub s: U256,
    /// The recovery id: bit 0 is the parity of `R.y`, bit 1 selects `R.x = r + N`.
    pub v: u64,
}

/// Recovers the public key `(x, y)` of a signature, or `None` when `r` or `s`
/// is outside `[1, N)`, `v > 3`, `R.x` is not a curve abscissa, or the key is
/// the point at infinity. High `s` is accepted, as by Ethereum's `ecrecover`
/// precompile before its own `s` bound; the key is `r⁻¹·(s·R − z·G)`. Every
/// `div` divisor is nonzero: `r ∈ [1, N)` and the key's `Z ≠ 0`.
pub fn recover<B: Backend>(backend: &mut B, signature: &Signature) -> Option<[U256; 2]> {
    let Signature { z, r, s, v } = *signature;
    if v > 3 || r == ZERO || !lt(&r, &N) || s == ZERO || !lt(&s, &N) {
        return None;
    }
    let mut f = Ctx { backend };

    f.phase(Phase::Lift);
    let x = if v >= 2 {
        let (x, carry) = add4(&r, &N);
        if carry || !lt(&x, &P) {
            return None;
        }
        x
    } else {
        r
    };
    let x2 = f.fmul(&x, &x);
    let alpha = f.ffma([Sign::Plus, Sign::Plus], [&x2, &x, &ZERO, &ZERO, &SEVEN]);
    f.phase(Phase::Sqrt);
    let mut y = f.fsqrt(&alpha)?;
    if y[0] & 1 != v & 1 {
        y = f.fneg(&y);
    }
    let point_r = Affine { x, y };

    f.phase(Phase::ScalarInverse);
    let r_inv = f.backend.div(Modulus::Order, &ONE, &r);
    f.phase(Phase::Split);
    let u1 = f.backend.fma(
        Modulus::Order,
        [Sign::Minus, Sign::Plus],
        [&ZERO, &ZERO, &z, &r_inv, &ZERO],
    );
    let u2 = f.backend.mul(Modulus::Order, &s, &r_inv);
    let q = f.double_mul(&u1, &u2, &point_r)?;
    if q.is_infinity() {
        return None;
    }

    f.phase(Phase::FieldInverse);
    let z_inv = f.backend.div(Modulus::Base, &ONE, &q.z);
    f.phase(Phase::Normalize);
    let z_inv2 = f.fmul(&z_inv, &z_inv);
    let z_inv3 = f.fmul(&z_inv2, &z_inv);
    Some([f.fmul(&q.x, &z_inv2), f.fmul(&q.y, &z_inv3)])
}
