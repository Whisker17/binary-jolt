//! Host checks of ECDSA verification against k256 signing and verification.
//! Every check runs on [`Guarded`], so no accepted or rejected input reaches
//! a zero divisor.
#![expect(
    clippy::unwrap_used,
    reason = "fixed test vectors and independent references"
)]

mod common;

use binary_jolt_secp256k1::{
    verify, verify_sec1, Backend, Modulus, Signature, N, ONE, P, U256, ZERO,
};
use common::Guarded;
use k256::ecdsa::signature::hazmat::PrehashVerifier;
use k256::ecdsa::{Signature as K256Signature, SigningKey, VerifyingKey};
use k256::{elliptic_curve::sec1::ToEncodedPoint, AffinePoint};
use num_bigint::BigUint;
use sha3::{Digest, Keccak256};

fn stream(label: &str, index: u64) -> [u8; 32] {
    Keccak256::new()
        .chain_update(label)
        .chain_update(index.to_le_bytes())
        .finalize()
        .into()
}

fn big(value: &U256) -> BigUint {
    BigUint::from_bytes_be(&value.to_be_bytes())
}

fn from_big(value: &BigUint) -> U256 {
    let digits = value.to_bytes_be();
    let mut bytes = [0; 32];
    bytes[32 - digits.len()..].copy_from_slice(&digits);
    U256::from_be_bytes(&bytes)
}

/// A k256 signature of `z` under `key`, with `s` low.
#[derive(Clone, Copy)]
struct Case {
    key: [u8; 65],
    z: [u8; 32],
    r: U256,
    s: U256,
}

impl Case {
    fn signed(index: u64, z: [u8; 32]) -> Self {
        let signer = SigningKey::from_bytes(&stream("key", index).into()).unwrap();
        let (signature, _) = signer.sign_prehash_recoverable(&z).unwrap();
        Self {
            key: signer
                .verifying_key()
                .to_encoded_point(false)
                .as_bytes()
                .try_into()
                .unwrap(),
            z,
            r: U256::from_be_bytes(&signature.r().to_bytes().into()),
            s: U256::from_be_bytes(&signature.s().to_bytes().into()),
        }
    }

    fn compact(&self) -> [u8; 64] {
        let mut bytes = [0; 64];
        bytes[..32].copy_from_slice(&self.r.to_be_bytes());
        bytes[32..].copy_from_slice(&self.s.to_be_bytes());
        bytes
    }

    fn ours(&self) -> bool {
        verify_sec1(&mut Guarded::default(), &self.key, &self.compact(), &self.z)
    }

    /// k256's verdict on the low-`s` form, since k256 rejects high `s`.
    fn reference(&self) -> bool {
        let Ok(key) = VerifyingKey::from_sec1_bytes(&self.key) else {
            return false;
        };
        let Ok(signature) = K256Signature::from_scalars(self.r.to_be_bytes(), self.s.to_be_bytes())
        else {
            return false;
        };
        let signature = signature.normalize_s().unwrap_or(signature);
        key.verify_prehash(&self.z, &signature).is_ok()
    }

    fn with_high_s(self) -> Self {
        Self {
            s: from_big(&(big(&N) - big(&self.s))),
            ..self
        }
    }
}

// keep: (c) ECDSA verification against k256 signatures
#[test]
fn verifies_k256_signatures_with_low_and_high_s() {
    for i in 0..64 {
        let case = Case::signed(i, stream("hash", i));
        assert!(case.reference() && case.ours(), "key {i}");
        assert!(case.with_high_s().ours(), "key {i}");
    }
}

// keep: (e) verifier rejects mutated signatures, hashes and keys
#[test]
fn verify_matches_k256_on_mutations() {
    fn flip(bytes: &mut [u8], bit: usize) {
        let last = bytes.len() - 1;
        bytes[last - bit / 8] ^= 1 << (bit % 8);
    }
    let mut verdicts = [0; 2];
    for i in 0..8 {
        let case = Case::signed(100 + i, stream("hash", 100 + i));
        let mut cases = vec![case, case.with_high_s()];
        for field in 0..5 {
            for bit in [0, 1, 63, 64, 127, 128, 200, 254, 255] {
                let mut mutated = case;
                let (mut r, mut s) = (case.r.to_be_bytes(), case.s.to_be_bytes());
                match field {
                    0 => flip(&mut r, bit),
                    1 => flip(&mut s, bit),
                    2 => flip(&mut mutated.z, bit),
                    3 => flip(&mut mutated.key[1..33], bit),
                    _ => flip(&mut mutated.key[33..], bit),
                }
                mutated.r = U256::from_be_bytes(&r);
                mutated.s = U256::from_be_bytes(&s);
                cases.push(mutated);
            }
        }
        for (j, case) in cases.iter().enumerate() {
            let verdict = case.reference();
            assert_eq!(case.ours(), verdict, "key {i} case {j}");
            verdicts[usize::from(verdict)] += 1;
        }
    }
    assert_eq!(verdicts, [8 * 45, 8 * 2]);
}

// keep: (e) verifier binds the reduced hash and public key
#[test]
fn verify_accepts_unreduced_hash() {
    for i in 0..16 {
        let mut z = stream("unreduced", i);
        z[..16].fill(0xff);
        let case = Case::signed(200 + i, z);
        let reduced = Case {
            z: from_big(&(big(&U256::from_be_bytes(&z)) - big(&N))).to_be_bytes(),
            ..case
        };
        let other = Case {
            z: stream("other", i),
            ..case
        };
        let other_reduced = Case {
            z: reduced.z,
            key: Case::signed(300 + i, z).key,
            ..case
        };
        for (case, verdict) in [
            (case, true),
            (reduced, true),
            (other, false),
            (other_reduced, false),
        ] {
            assert_eq!(case.reference(), verdict, "hash {i}");
            assert_eq!(case.ours(), verdict, "hash {i}");
        }
    }
}

// keep: (e) verifier rejects malformed SEC1 keys
#[test]
fn verify_rejects_malformed_keys() {
    let case = Case::signed(7, stream("hash", 7));
    assert!(case.ours());
    let mut keys = Vec::new();
    for tag in [0x00, 0x02, 0x03, 0x06, 0x07] {
        let mut key = case.key;
        key[0] = tag;
        keys.push(key);
    }
    let y = big(&U256::from_be_bytes(&case.key[33..].try_into().unwrap()));
    let mut key = case.key;
    key[33..].copy_from_slice(&from_big(&((y + 1_u32) % big(&P))).to_be_bytes());
    keys.push(key);
    for key in keys {
        assert!(!Case { key, ..case }.ours(), "{key:02x?}");
    }
}

fn hex(digits: &str) -> U256 {
    from_big(&BigUint::parse_bytes(digits.as_bytes(), 16).unwrap())
}

/// A signature `(r, s)` of `z` under the key `(x, y)`. With `z = 0` and
/// `r = s`, `u1·G + u2·Q = Q`, so the signature verifies exactly when the key
/// is admitted and `x mod N = r`.
fn algebraic(z: U256, r: U256, s: U256, [x, y]: [U256; 2]) -> Case {
    let mut key = [4; 65];
    key[1..33].copy_from_slice(&x.to_be_bytes());
    key[33..].copy_from_slice(&y.to_be_bytes());
    Case {
        key,
        z: z.to_be_bytes(),
        r,
        s,
    }
}

fn plus_p(value: U256) -> U256 {
    from_big(&(big(&value) + big(&P)))
}

/// `(1, 0)` is off the curve (`0 ≠ 1 + 7`), yet without the curve check
/// `u2·Q = Q` has `x = r`.
// keep: (e) verifier rejects an off-curve key with a matching x-coordinate
#[test]
fn verify_rejects_off_curve_key() {
    let case = algebraic(ZERO, ONE, ONE, [ONE, ZERO]);
    assert!(!case.reference());
    assert!(!case.ours());
}

/// The key `(1, y)` verifies; `(1 + P, y)` names the same point and must not.
// keep: (e) verifier rejects noncanonical x-coordinates
#[test]
fn verify_rejects_x_alias() {
    let y = hex("4218f20ae6c646b363db68605822fb14264ca8d2587fdd6fbc750d587e76a7ee");
    let canonical = algebraic(ZERO, ONE, ONE, [ONE, y]);
    assert!(canonical.reference() && canonical.ours());
    let alias = algebraic(ZERO, ONE, ONE, [plus_p(ONE), y]);
    assert!(!alias.reference());
    assert!(!alias.ours());
}

/// The key `(x, 1)` with `r = s = x` verifies; `(x, 1 + P)` must not.
// keep: (e) verifier rejects noncanonical y-coordinates
#[test]
fn verify_rejects_y_alias() {
    let x = hex("1fe1e5ef3fceb5c135ab7741333ce5a6e80d68167653f6b2b24bcbcfaaaff507");
    let canonical = algebraic(ZERO, x, x, [x, ONE]);
    assert!(canonical.reference() && canonical.ours());
    let alias = algebraic(ZERO, x, x, [x, plus_p(ONE)]);
    assert!(!alias.reference());
    assert!(!alias.ours());
}

/// The result's `x = N + 2` lies in `[N, P)`, so it matches `r = 2` only
/// after the final reduction modulo `N`.
// keep: (c) ECDSA compares the result x-coordinate modulo the group order
#[test]
fn verify_reduces_x_modulo_n() {
    let x = from_big(&(big(&N) + 2_u32));
    let y = hex("36b1aa62eb77c1973025cbcbea9740eed8eacdab8772268b395064453269d1d3");
    let two = U256([2, 0, 0, 0]);
    let case = algebraic(ZERO, two, two, [x, y]);
    assert!(case.reference());
    assert!(case.ours());
}

// keep: (e) verifier rejects invalid scalars and the point at infinity
#[test]
fn verify_rejects_scalars_and_infinity() {
    let case = Case::signed(9, stream("hash", 9));
    for bad in [U256::default(), N, U256([u64::MAX; 4])] {
        assert!(!Case { r: bad, ..case }.ours());
        assert!(!Case { s: bad, ..case }.ours());
    }
    let mut z = case.z;
    z[31] ^= 1;
    assert!(!Case { z, ..case }.ours());

    // Key G with r = 2, s = 1 and z = N − 2: u1·G + u2·G = N·G = ∞.
    let generator = AffinePoint::GENERATOR.to_encoded_point(false);
    let key = [generator.x(), generator.y()]
        .map(|coordinate| U256::from_be_bytes(&(*coordinate.unwrap()).into()));
    let signature = Signature {
        z: U256([N[0] - 2, N[1], N[2], N[3]]),
        r: U256([2, 0, 0, 0]),
        s: ONE,
        v: 0,
    };
    let mut backend = Guarded::default();
    assert!(!verify(&mut backend, &key, &signature));
    // The scalar inverse runs; the field inverse of `Z = 0` does not.
    assert_eq!(backend.divisions, [0, 1]);
}

/// The guard behind every check above fails on a divisor that is a multiple
/// of its modulus.
// keep: (e) the backend check rejects divisors congruent to zero
#[test]
#[should_panic(expected = "zero divisor modulo Base")]
fn no_zero_inverse() {
    let _quotient = Guarded::default().div(Modulus::Base, &ONE, &P);
}
