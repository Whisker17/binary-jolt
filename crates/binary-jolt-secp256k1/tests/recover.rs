//! Host checks of the guest library against independent ground truth: k256
//! signatures and recovery, num-bigint products and published Ethereum
//! `ecrecover` vectors.
#![expect(
    clippy::unwrap_used,
    reason = "fixed test vectors and independent references"
)]

mod common;

use binary_jolt_secp256k1::{
    recover, recover_sec1, Backend, Modulus, Sign, Signature, Software, N, ONE, P, U256, ZERO,
};
use common::Guarded;
use k256::ecdsa::{RecoveryId, Signature as K256Signature, SigningKey, VerifyingKey};
use k256::{elliptic_curve::sec1::ToEncodedPoint, AffinePoint};
use num_bigint::BigUint;
use sha3::{Digest, Keccak256};

fn limbs(bytes: &[u8]) -> U256 {
    let bytes: [u8; 32] = bytes.try_into().unwrap();
    U256(core::array::from_fn(|i| {
        u64::from_be_bytes(bytes[24 - 8 * i..32 - 8 * i].try_into().unwrap())
    }))
}

fn bytes(value: &U256) -> [u8; 32] {
    let mut out = [0; 32];
    for (i, limb) in value.iter().enumerate() {
        out[24 - 8 * i..32 - 8 * i].copy_from_slice(&limb.to_be_bytes());
    }
    out
}

fn big(value: &U256) -> BigUint {
    BigUint::from_bytes_be(&bytes(value))
}

fn from_big(value: &BigUint) -> U256 {
    let digits = value.to_bytes_be();
    let mut out = [0; 32];
    out[32 - digits.len()..].copy_from_slice(&digits);
    limbs(&out)
}

fn hex(text: &str) -> Vec<u8> {
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap())
        .collect()
}

fn stream(label: &str, index: u64) -> [u8; 32] {
    Keccak256::new()
        .chain_update(label)
        .chain_update(index.to_le_bytes())
        .finalize()
        .into()
}

fn ours(z: &[u8], r: &U256, s: &U256, v: u64) -> Option<[u8; 64]> {
    let signature = Signature {
        z: limbs(z),
        r: *r,
        s: *s,
        v,
    };
    recover(&mut Guarded::default(), &signature).map(|[x, y]| {
        let mut key = [0; 64];
        key[..32].copy_from_slice(&bytes(&x));
        key[32..].copy_from_slice(&bytes(&y));
        key
    })
}

fn uncompressed(key: &VerifyingKey) -> [u8; 64] {
    key.to_encoded_point(false).as_bytes()[1..]
        .try_into()
        .unwrap()
}

fn address(key: &[u8; 64]) -> [u8; 20] {
    Keccak256::digest(key)[12..].try_into().unwrap()
}

/// Boundary operands `0, 1, 2^256 − 1, m, m ± 1, m ± 2` and 400 pseudorandom
/// values below `2^256`.
fn operands(m: &U256) -> Vec<U256> {
    let mut values = vec![ZERO, ONE, U256([u64::MAX; 4]), *m];
    for delta in [1_u64, 2] {
        let mut below = *m;
        below[0] -= delta;
        let mut above = *m;
        above[0] += delta;
        values.extend([below, above]);
    }
    values.extend((0..400).map(|i| limbs(&stream("operand", i))));
    values
}

// keep: (c) unreduced modular operations against BigUint
#[test]
fn software_classes_match_num_bigint_for_unreduced_inputs() {
    for (modulus, m) in [(Modulus::Base, P), (Modulus::Order, N)] {
        let big_m = big(&m);
        let values = operands(&m);
        let pairs = values
            .iter()
            .flat_map(|a| values.iter().take(10).map(move |b| (*a, *b)))
            .chain(values.iter().copied().zip(values.iter().copied().skip(1)));
        for (a, b) in pairs {
            let product = Software.mul(modulus, &a, &b);
            assert_eq!(big(&product), big(&a) * big(&b) % &big_m, "{modulus:?}");
            if big(&b) % &big_m != BigUint::ZERO {
                let quotient = Software.div(modulus, &a, &b);
                assert!(big(&quotient) < big_m);
                assert_eq!(
                    big(&quotient) * big(&b) % &big_m,
                    big(&a) % &big_m,
                    "{modulus:?}"
                );
            }
        }
        let signs = [Sign::Plus, Sign::Minus];
        for (i, window) in values.windows(5).enumerate() {
            let [x0, y0, x1, y1, z] = [0, 1, 2, 3, 4].map(|j| window[j]);
            let [s1, s2] = [signs[i % 2], signs[i / 2 % 2]];
            let signed = |sign: Sign, value: BigUint| match sign {
                Sign::Plus => value % &big_m,
                Sign::Minus => (&big_m - value % &big_m) % &big_m,
            };
            let expected =
                (big(&x0) * big(&y0) + signed(s1, big(&x1) * big(&y1)) + signed(s2, big(&z)))
                    % &big_m;
            let result = Software.fma(modulus, [s1, s2], [&x0, &y0, &x1, &y1, &z]);
            assert_eq!(big(&result), expected, "{modulus:?} {i}");
        }
    }
}

// keep: (c) recovery against k256 across parities and high s
#[test]
fn recovers_k256_signatures_with_both_parities_and_high_s() {
    let n = big(&N);
    let mut parities = [0; 2];
    for i in 0..256 {
        let key = SigningKey::from_bytes(&stream("key", i).into()).unwrap();
        // Every eighth hash is at least N, so the guest must reduce it.
        let mut prehash = stream("hash", i);
        if i % 8 == 0 {
            prehash[..16].fill(0xff);
        }
        let (signature, id) = key.sign_prehash_recoverable(&prehash).unwrap();
        let expected = uncompressed(key.verifying_key());
        let r = limbs(&signature.r().to_bytes());
        let s = limbs(&signature.s().to_bytes());
        let v = u64::from(id.to_byte());
        assert!(v < 2, "a k256 signature has an unreduced x");
        parities[v as usize] += 1;
        assert_eq!(ours(&prehash, &r, &s, v), Some(expected), "key {i}");
        // (r, N − s) is the same signature with −R, whose y parity flips.
        let high = from_big(&(&n - big(&s)));
        assert_eq!(ours(&prehash, &r, &high, v ^ 1), Some(expected), "key {i}");
    }
    assert!(parities.iter().all(|&count| count > 64), "{parities:?}");
}

// keep: (d) recovery against published Ethereum vectors
#[test]
fn recovers_published_ethereum_vectors() {
    // (hash, v, r, s, address): the Solidity documentation's `ecrecover`
    // example and the "ValidKey" vector of go-ethereum's
    // `core/vm/testdata/precompiles/ecRecover.json`, whose `s` is high.
    let vectors = [
        (
            "456e9aea5e197a1f1af7a3e85a3212fa4049a3ba34c2289b4c860fc0b0c64ef3",
            28,
            "9242685bf161793cc25603c231bc2f568eb630ea16aa137d2664ac8038825608",
            "4f8ae3bd7535248d0bd448298cc2e2071e56992d0774dc340c368ae950852ada",
            "7156526fbd7a3c72969b54f64e42c10fbb768c8a",
        ),
        (
            "18c547e4f7b0f325ad1e56f57e26c745b09a3e503d86e00e5255ff7f715d3d1c",
            28,
            "73b1693892219d736caba55bdb67216e485557ea6b6af75f37096c9aa6a5a75f",
            "eeb940b1d03b21e36b0e47e79769f095fe2ab855bd91e3a38756b7d75a9c4549",
            "a94f5374fce5edbc8e2a8697c15331677e6ebf0b",
        ),
    ];
    for (hash, v, r, s, expected) in vectors {
        let (hash, r, s) = (hex(hash), hex(r), hex(s));
        // k256 recovers only low-s signatures: (r, N − s) with the other id.
        let mut signature = K256Signature::from_slice(&[r.as_slice(), &s].concat()).unwrap();
        let mut id = v - 27;
        if let Some(low) = signature.normalize_s() {
            signature = low;
            id ^= 1;
        }
        let reference = VerifyingKey::recover_from_prehash(
            &hash,
            &signature,
            RecoveryId::from_byte(id).unwrap(),
        )
        .unwrap();
        assert_eq!(address(&uncompressed(&reference)).to_vec(), hex(expected));
        let key = ours(&hash, &limbs(&r), &limbs(&s), u64::from(v - 27)).unwrap();
        assert_eq!(key, uncompressed(&reference));
    }
}

// keep: (e) recovery rejects invalid scalars, points and IDs
#[test]
fn recovers_x_reduced_ids_and_rejects_off_curve_and_out_of_range_inputs() {
    let prehash = stream("reduced", 0);
    let s = limbs(&stream("reduced", 1));
    let s = if big(&s) < big(&N) / 2u32 {
        s
    } else {
        U256([s[0], s[1], s[2], 0])
    };
    let (mut recovered, mut rejected) = (0, 0);
    for small in 1..64_u64 {
        let r = U256([small, 0, 0, 0]);
        let signature = K256Signature::from_scalars(bytes(&r), bytes(&s)).unwrap();
        for id in 0..4 {
            let expected = VerifyingKey::recover_from_prehash(
                &prehash,
                &signature,
                RecoveryId::from_byte(id).unwrap(),
            )
            .ok()
            .map(|key| uncompressed(&key));
            assert_eq!(
                ours(&prehash, &r, &s, u64::from(id)),
                expected,
                "r {small} v {id}"
            );
            if id >= 2 {
                if expected.is_some() {
                    recovered += 1;
                } else {
                    rejected += 1;
                }
            }
        }
    }
    assert!(recovered > 8 && rejected > 8, "{recovered} {rejected}");

    for (r, s, v) in [(ZERO, ONE, 0), (ONE, ZERO, 0), (N, ONE, 0), (ONE, N, 1)] {
        assert_eq!(ours(&prehash, &r, &s, v), None);
    }
    assert_eq!(ours(&prehash, &U256([2, 0, 0, 0]), &s, 4), None);
}

fn scalar(value: u8) -> [u8; 32] {
    let mut bytes = [0; 32];
    bytes[31] = value;
    bytes
}

fn compact(r: [u8; 32], s: [u8; 32]) -> [u8; 64] {
    let mut bytes = [0; 64];
    bytes[..32].copy_from_slice(&r);
    bytes[32..].copy_from_slice(&s);
    bytes
}

/// The recovery edges of jeth's libsecp256k1 provider
/// (`crates/rv64-guest/src/secp_software.rs`, `software_secp_keeps_recovery_edges`),
/// through the byte interface.
// keep: (e) SEC1 recovery rejects infinity, invalid coordinates and overflow
#[test]
fn recovery_edges_match_jeth() {
    let msg = scalar(1);
    let ours = |compact: &[u8; 64], v: u8| recover_sec1(&mut Guarded::default(), compact, &msg, v);
    for id in [2, 3] {
        // x = N + 2 lies on the curve; each parity gives a key.
        let bytes = compact(scalar(2), scalar(1));
        let expected = VerifyingKey::recover_from_prehash(
            &msg,
            &K256Signature::from_slice(&bytes).unwrap(),
            RecoveryId::from_byte(id).unwrap(),
        )
        .unwrap()
        .to_encoded_point(false);
        assert_eq!(ours(&bytes, id).unwrap().as_slice(), expected.as_bytes());
    }
    let generator = AffinePoint::GENERATOR.to_encoded_point(false);
    let gx: [u8; 32] = generator.x().unwrap().as_slice().try_into().unwrap();
    for (bytes, v) in [
        // R = G with s = z = 1 recovers the point at infinity.
        (compact(gx, scalar(1)), 0),
        (compact(scalar(0), scalar(1)), 0),
        (compact(scalar(2), scalar(0)), 0),
        (compact([0xff; 32], scalar(1)), 0),
        // x = N + 1 is not a curve abscissa.
        (compact(scalar(1), scalar(1)), 2),
        // r + N overflows 2^256.
        (compact([0x80; 32], scalar(1)), 2),
    ] {
        assert_eq!(ours(&bytes, v), None, "{bytes:02x?} {v}");
    }
}
