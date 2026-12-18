//! Host checks of P-256 ECDSA verification against RustCrypto's `p256`.
//! Every check runs on [`Guarded`], so no accepted or rejected input reaches
//! a zero inverse.
#![expect(
    clippy::unwrap_used,
    reason = "fixed test vectors and independent references"
)]

use binary_jolt_secp256k1::p256::{verify, Backend, Software, N, P};
use binary_jolt_secp256k1::{Modulus, Signature, ONE, U256, ZERO};
use num_bigint::BigUint;
use p256::ecdsa::signature::hazmat::{PrehashSigner, PrehashVerifier};
use p256::ecdsa::{Signature as P256Signature, SigningKey, VerifyingKey};
use p256::{elliptic_curve::sec1::ToEncodedPoint, ProjectivePoint};
use sha3::{Digest, Keccak256};

/// [`Software`] that fails the test on an inverse of a multiple of its
/// modulus, the input on which the tracer aborts `INVMOD`, and counts
/// inverses modulo `P` and `N`.
#[derive(Default)]
struct Guarded {
    inverses: [usize; 2],
}

impl Backend for Guarded {
    fn mul(&mut self, modulus: Modulus, a: &U256, b: &U256) -> U256 {
        Software.mul(modulus, a, b)
    }

    fn inv(&mut self, modulus: Modulus, b: &U256) -> U256 {
        let m = if modulus == Modulus::Base { P } else { N };
        assert!(![ZERO, m].contains(b), "zero inverse modulo {modulus:?}");
        self.inverses[usize::from(modulus == Modulus::Order)] += 1;
        Software.inv(modulus, b)
    }
}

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

/// A key `(x, y)`, a hash `z` and a signature `(r, s)`.
#[derive(Clone, Copy)]
struct Case {
    key: [U256; 2],
    z: U256,
    r: U256,
    s: U256,
}

impl Case {
    /// A `p256` signature of `z` under the `index`-th key.
    fn signed(index: u64, z: [u8; 32]) -> Self {
        let signer = SigningKey::from_bytes(&stream("key", index).into()).unwrap();
        let signature: P256Signature = signer.sign_prehash(&z).unwrap();
        let point = signer.verifying_key().to_encoded_point(false);
        Self {
            key: [point.x().unwrap(), point.y().unwrap()]
                .map(|coordinate| U256::from_be_bytes(&(*coordinate).into())),
            z: U256::from_be_bytes(&z),
            r: U256::from_be_bytes(&signature.r().to_bytes().into()),
            s: U256::from_be_bytes(&signature.s().to_bytes().into()),
        }
    }

    fn ours(&self) -> bool {
        self.ours_with(&mut Guarded::default())
    }

    fn ours_with(&self, backend: &mut Guarded) -> bool {
        let signature = Signature {
            z: self.z,
            r: self.r,
            s: self.s,
            v: 0,
        };
        verify(backend, &self.key, &signature)
    }

    /// `p256`'s verdict on the low-`s` form.
    fn reference(&self) -> bool {
        let mut sec1 = [4; 65];
        sec1[1..33].copy_from_slice(&self.key[0].to_be_bytes());
        sec1[33..].copy_from_slice(&self.key[1].to_be_bytes());
        let Ok(key) = VerifyingKey::from_sec1_bytes(&sec1) else {
            return false;
        };
        let Ok(signature) = P256Signature::from_scalars(self.r.to_be_bytes(), self.s.to_be_bytes())
        else {
            return false;
        };
        let signature = signature.normalize_s().unwrap_or(signature);
        key.verify_prehash(&self.z.to_be_bytes(), &signature)
            .is_ok()
    }

    fn with_high_s(self) -> Self {
        Self {
            s: from_big(&(big(&N) - big(&self.s))),
            ..self
        }
    }
}

// keep: (c) P-256 verification against p256 signatures
#[test]
fn verifies_p256_signatures_with_low_and_high_s() {
    for i in 0..32 {
        let case = Case::signed(i, stream("hash", i));
        assert!(case.reference() && case.ours(), "key {i}");
        assert!(case.with_high_s().ours(), "key {i}");
    }
}

// keep: (e) verifier rejects mutated signatures, hashes and keys
#[test]
fn verify_matches_p256_on_mutations() {
    let mut verdicts = [0; 2];
    for i in 0..6 {
        let case = Case::signed(100 + i, stream("hash", 100 + i));
        let mut cases = vec![case, case.with_high_s()];
        for field in 0..5 {
            for bit in [0, 1, 63, 64, 127, 128, 200, 254, 255] {
                let mut mutated = case;
                let value = match field {
                    0 => &mut mutated.r,
                    1 => &mut mutated.s,
                    2 => &mut mutated.z,
                    3 => &mut mutated.key[0],
                    _ => &mut mutated.key[1],
                };
                value[bit / 64] ^= 1 << (bit % 64);
                cases.push(mutated);
            }
        }
        for (j, case) in cases.iter().enumerate() {
            let verdict = case.reference();
            assert_eq!(case.ours(), verdict, "key {i} case {j}");
            verdicts[usize::from(verdict)] += 1;
        }
    }
    assert_eq!(verdicts, [6 * 45, 6 * 2]);
}

/// The curve point with the least `x ≥ start`, by `y = (x³ − 3x + b)^((P+1)/4)`.
fn point_from(start: &BigUint) -> [U256; 2] {
    let p = big(&P);
    let b = BigUint::parse_bytes(
        b"5ac635d8aa3a93e7b3ebbd55769886bc651d06b0cc53b0f63bce3c3e27d2604b",
        16,
    )
    .unwrap();
    let mut x = start.clone();
    loop {
        let alpha = (x.modpow(&3_u32.into(), &p) + &p * 3_u32 - &x * 3_u32 + &b) % &p;
        let y = alpha.modpow(&((&p + 1_u32) / 4_u32), &p);
        if &y * &y % &p == alpha {
            return [from_big(&x), from_big(&y)];
        }
        x += 1_u32;
    }
}

/// With `z = 0` and `r = s`, `u1·G + u2·Q = Q`, so the signature verifies
/// exactly when the key is admitted and `x mod N = r`.
fn algebraic(key: [U256; 2], r: U256) -> Case {
    Case {
        key,
        z: ZERO,
        r,
        s: r,
    }
}

// keep: (e) verifier rejects off-curve and noncanonical keys
#[test]
fn verify_rejects_malformed_keys() {
    let [x, y] = point_from(&BigUint::from(1_u32));
    let canonical = algebraic([x, y], x);
    assert!(canonical.reference() && canonical.ours());
    let off_curve = from_big(&((big(&y) + 1_u32) % big(&P)));
    let alias = from_big(&(big(&x) + big(&P)));
    for key in [[x, off_curve], [alias, y], [ZERO, ZERO]] {
        let case = algebraic(key, x);
        assert!(!case.reference(), "{key:?}");
        assert!(!case.ours(), "{key:?}");
    }
}

/// `s = N + r` has the residue of the valid `s = r`. With `z = 0`, `r = 0`
/// and `r = N` give `u1 = u2 = 0`, which the ladder rejects anyway, so each
/// case also checks that the range check rejects it before inverting `s`.
// keep: (e) verifier rejects r and s outside [1, N)
#[test]
fn verify_rejects_out_of_range_scalars() {
    let key = point_from(&BigUint::from(1_u32));
    let valid = algebraic(key, key[0]);
    assert!(valid.reference() && valid.ours());
    let cases = [ZERO, N, from_big(&(big(&N) + big(&key[0])))]
        .map(|s| Case { s, ..valid })
        .into_iter()
        .chain([ZERO, N].map(|r| Case { r, ..valid }));
    for case in cases {
        let label = format!("r {:?} s {:?}", case.r, case.s);
        assert!(!case.reference(), "{label}");
        let mut backend = Guarded::default();
        assert!(!case.ours_with(&mut backend), "{label}");
        assert_eq!(backend.inverses[1], 0, "{label}");
    }
}

/// The result's `x` lies in `[N, P)`, so it matches `r = x − N` only after
/// the final reduction modulo `N`.
// keep: (c) ECDSA compares the result x-coordinate modulo the group order
#[test]
fn verify_reduces_x_modulo_n() {
    let key = point_from(&big(&N));
    let r = from_big(&(big(&key[0]) - big(&N)));
    let case = algebraic(key, r);
    assert!(case.reference());
    assert!(case.ours());
}

fn coordinates(point: ProjectivePoint) -> [U256; 2] {
    let point = point.to_affine().to_encoded_point(false);
    [point.x().unwrap(), point.y().unwrap()]
        .map(|coordinate| U256::from_be_bytes(&(*coordinate).into()))
}

/// Equal and opposite points meet in the ladder's additions, and a sum can be
/// the identity; none of these inverts zero.
// keep: (e) verifier handles exceptional additions and rejects the identity
#[test]
fn verify_handles_exceptional_additions() {
    let g = ProjectivePoint::GENERATOR;
    let r = from_big(&(big(&coordinates(g + g)[0]) % big(&N)));
    // `u1 = u2 = 1`: `G + G` doubles, `G + (−G)` is the identity.
    let doubled = Case {
        key: coordinates(g),
        z: r,
        r,
        s: r,
    };
    assert!(doubled.reference() && doubled.ours());
    let opposite = Case {
        key: coordinates(-g),
        ..doubled
    };
    assert!(!opposite.reference() && !opposite.ours());

    // `u1 = N − 2`, `u2 = 2` under the key `G`: the sum is `N·G`.
    let two = U256([2, 0, 0, 0]);
    let identity = Signature {
        z: U256([N[0] - 2, N[1], N[2], N[3]]),
        r: two,
        s: ONE,
        v: 0,
    };
    let mut backend = Guarded::default();
    assert!(!verify(&mut backend, &coordinates(g), &identity));
    assert_eq!(backend.inverses[1], 1);
}

// keep: (c) software products and inverses at limb boundaries against BigUint
#[test]
fn software_matches_num_bigint() {
    let max = U256([u64::MAX; 4]);
    for (modulus, value) in [(Modulus::Base, P), (Modulus::Order, N)] {
        let m = big(&value);
        let below = from_big(&(&m - 1_u32));
        let values = [
            ONE,
            U256([2, 0, 0, 0]),
            below,
            value,
            from_big(&(&m + 1_u32)),
            max,
        ];
        for a in values {
            for b in values {
                let product = Software.mul(modulus, &a, &b);
                assert_eq!(big(&product), big(&a) * big(&b) % &m);
            }
            if big(&a) % &m != BigUint::ZERO {
                let inverse = Software.inv(modulus, &a);
                assert_eq!(big(&inverse) * big(&a) % &m, BigUint::from(1_u32));
            }
        }
    }
}
