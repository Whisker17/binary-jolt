use crate::primitives::packed::from_limbs;
use jolt_field::{
    Accumulator, CanonicalBytes, CanonicalEncoding, F128Accumulator, Field, One, Zero, F128,
};
use sha2::{Digest, Sha256};

const FIELD_VECTORS: &str = include_str!("../tests/data/field-vectors.txt");

// keep: (c) frozen reference vectors for the field operations used by the reduction.
#[test]
fn field_matches_flock_vectors() {
    let digest: [u8; 32] = Sha256::digest(FIELD_VECTORS.as_bytes()).into();
    assert_eq!(
        digest,
        [
            0xdd, 0xcb, 0x52, 0xf2, 0x33, 0xe6, 0x98, 0x8a, 0xa9, 0x04, 0x7d, 0x2a, 0xed, 0x8e,
            0x02, 0x6d, 0xca, 0xb8, 0x56, 0x0a, 0x28, 0x11, 0x18, 0xd7, 0x4b, 0x00, 0x36, 0x4e,
            0xca, 0xdf, 0xeb, 0x5e,
        ]
    );

    let mut product_sum = F128Accumulator::default();
    let mut partitions = [F128Accumulator::default(); 2];
    let mut expected_sum = F128::zero();
    for (line_number, line) in FIELD_VECTORS.lines().enumerate() {
        if line.starts_with('#') {
            continue;
        }
        let mut words = line.split_whitespace();
        let kind = words.next().unwrap();
        let limbs: Vec<u64> = words
            .map(|w| u64::from_str_radix(w.strip_prefix("0x").unwrap(), 16).unwrap())
            .collect();
        let field = |i| from_limbs(limbs[i], limbs[i + 1]);
        let (a, b, product) = (field(0), field(2), field(4));
        let mut bytes = [0; F128::NUM_BYTES];
        a.to_bytes_le(&mut bytes);
        assert_eq!(F128::from_bytes_le_checked(&bytes), Some(a));
        assert_eq!(&bytes[..8], &limbs[0].to_le_bytes());
        assert_eq!(&bytes[8..], &limbs[1].to_le_bytes());
        match kind {
            "T" => {
                assert_eq!(limbs.len(), 8);
                assert_eq!(a * b, product);
                assert_eq!(a.inverse(), Some(field(6)));
                assert_eq!(a * field(6), F128::one());
            }
            "U" => {
                assert_eq!(limbs.len(), 6);
                let mut single = F128Accumulator::default();
                single.fmadd(a, b);
                assert_eq!(single.reduce(), product);
            }
            _ => panic!("unknown vector kind"),
        }
        product_sum.fmadd(a, b);
        partitions[line_number % 2].fmadd(a, b);
        expected_sum += product;
        assert_eq!(product_sum.reduce(), expected_sum);
    }
    let mut merged = partitions[0];
    merged.merge(partitions[1]);
    assert_eq!(merged.reduce(), expected_sum);
    merged.merge(product_sum);
    assert_eq!(merged.reduce(), F128::zero());
}

#[test]
fn field_boundary_coefficients() {
    let top = F128::from_raw(1 << 127);
    let x = F128::from_raw(2);
    assert_eq!(top * x, F128::from_raw(0x87));
    assert_eq!(F128Accumulator::default().reduce(), F128::zero());
    for i in 0..128 {
        let bit = F128::from_raw(1 << i);
        assert_eq!(bit * F128::zero(), F128::zero());
        assert_eq!(bit * F128::one(), bit);
        assert_eq!(bit + bit, F128::zero());
        assert_eq!(bit * bit.inverse().unwrap(), F128::one());
        let mut sum = F128Accumulator::default();
        sum.fmadd(bit, top);
        sum.fmadd(bit, top);
        assert_eq!(sum.reduce(), F128::zero());
    }
}

#[test]
fn inverse_of_zero_is_rejected() {
    assert_eq!(F128::zero().inverse(), None);
}
