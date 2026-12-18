use crate::arithmetic::{canonical, lt};
use crate::{Affine, Backend, Ctx, Modulus, Phase, Sign, Signature, N, ONE, P, SEVEN, U256, ZERO};

/// Whether `(r, s)` is an ECDSA signature of the hash `z` under the public
/// key `(x, y)`; `v` is ignored. Rejects `r` or `s` outside `[1, N)`, a key
/// coordinate at least `P`, a key off the curve, and `u1·G + u2·Q = ∞` for
/// `u1 = z/s`, `u2 = r/s`. Accepts high `s`: `(r, s)` and `(r, N − s)` verify
/// together. Every `div` divisor is nonzero: `s ∈ [1, N)` and the sum's
/// `Z ≠ 0`.
pub fn verify<B: Backend>(backend: &mut B, key: &[U256; 2], signature: &Signature) -> bool {
    let Signature { z, r, s, .. } = *signature;
    let [x, y] = *key;
    if r == ZERO || !lt(&r, &N) || s == ZERO || !lt(&s, &N) || !lt(&x, &P) || !lt(&y, &P) {
        return false;
    }
    let mut f = Ctx { backend };
    let x2 = f.fmul(&x, &x);
    let alpha = f.ffma([Sign::Plus, Sign::Plus], [&x2, &x, &ZERO, &ZERO, &SEVEN]);
    if f.fmul(&y, &y) != alpha {
        return false;
    }

    f.phase(Phase::ScalarInverse);
    let s_inv = f.backend.div(Modulus::Order, &ONE, &s);
    f.phase(Phase::Split);
    let u1 = f.backend.mul(Modulus::Order, &z, &s_inv);
    let u2 = f.backend.mul(Modulus::Order, &r, &s_inv);
    let Some(q) = f.double_mul(&u1, &u2, &Affine { x, y }) else {
        return false;
    };
    if q.is_infinity() {
        return false;
    }

    f.phase(Phase::FieldInverse);
    let z_inv = f.backend.div(Modulus::Base, &ONE, &q.z);
    f.phase(Phase::Normalize);
    let z_inv2 = f.fmul(&z_inv, &z_inv);
    let x = f.fmul(&q.x, &z_inv2);
    canonical(&x, &N) == r
}
