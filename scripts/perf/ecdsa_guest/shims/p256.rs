//! The part of `jolt-inlines-p256`'s API that Jolt's `p256-ecdsa-verify`
//! guest calls, on Binary Jolt's P-256 verifier and its Xbigint instructions.
//! Inputs that Jolt's crate rejects are rejected here too.
#![no_std]

use binary_jolt_secp256k1::p256::{verify, Native, N, P};
use binary_jolt_secp256k1::{Signature, U256, ZERO};
pub use jolt_platform::{spoil_proof, UnwrapOrSpoilProof};

#[derive(Clone, Copy, Debug)]
pub enum P256Error {
    InvalidFqElement,
    InvalidFrElement,
    ZeroMessageHash,
    RxMismatch,
}

/// Whether `a < m`, comparing limbs from the most significant.
fn below(a: &[u64; 4], m: &U256) -> bool {
    for i in (0..4).rev() {
        if a[i] != m.0[i] {
            return a[i] < m.0[i];
        }
    }
    false
}

/// A scalar below the group order.
#[derive(Clone, Copy, Debug)]
pub struct P256Fr(U256);

impl P256Fr {
    pub fn from_u64_arr(arr: &[u64; 4]) -> Result<Self, P256Error> {
        if below(arr, &N) {
            Ok(Self(U256(*arr)))
        } else {
            Err(P256Error::InvalidFrElement)
        }
    }
}

/// Coordinates below the field prime. `verify` checks the curve equation,
/// which also rejects `(0, 0)`, Jolt's encoding of the identity.
#[derive(Clone, Copy, Debug)]
pub struct P256Point([U256; 2]);

impl P256Point {
    pub fn from_u64_arr(arr: &[u64; 8]) -> Result<Self, P256Error> {
        let x = [arr[0], arr[1], arr[2], arr[3]];
        let y = [arr[4], arr[5], arr[6], arr[7]];
        if below(&x, &P) && below(&y, &P) {
            Ok(Self([U256(x), U256(y)]))
        } else {
            Err(P256Error::InvalidFqElement)
        }
    }
}

/// Jolt's checks: a nonzero hash, nonzero `r` and `s`, a key on the curve
/// other than the identity, and `x(u1·G + u2·Q) ≡ r mod N`.
pub fn ecdsa_verify(z: P256Fr, r: P256Fr, s: P256Fr, q: P256Point) -> Result<(), P256Error> {
    if z.0 == ZERO {
        return Err(P256Error::ZeroMessageHash);
    }
    let signature = Signature {
        z: z.0,
        r: r.0,
        s: s.0,
        v: 0,
    };
    if verify(&mut Native::default(), &q.0, &signature) {
        Ok(())
    } else {
        Err(P256Error::RxMismatch)
    }
}
