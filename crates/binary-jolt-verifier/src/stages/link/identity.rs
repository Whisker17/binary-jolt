//! Algebraic and Zbc checks for the canonical record identity recipes.

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "test assertions fail on malformed fixtures"
)]
mod tests {
    use crate::stages::link::record::RecordCheck;
    use jolt_field::{Zero, F128};

    // keep: (e) the field identity detects changes to every product bit
    #[test]
    fn field_identity_random_and_edges() {
        let relation = RecordCheck::gf_identity(0).unwrap();
        let mut words = vec![0, 1, u128::MAX, 1_u128 << 127, 1_u128 << 63];
        let mut seed = 0x0123_4567_89ab_cdef_u128;
        for _ in 0..32 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            words.push(seed);
        }
        for &a in &words {
            for &b in &words {
                let a = F128::from_raw(a);
                let b = F128::from_raw(b);
                let product = a * b;
                let eq = F128::from_raw(0x0001_2345);
                assert_eq!(
                    relation.evaluate(&[eq, a, b, product]).unwrap(),
                    F128::zero()
                );
                for bit in 0..128 {
                    assert_ne!(
                        relation
                            .evaluate(&[eq, a, b, product + F128::from_raw(1 << bit)])
                            .unwrap(),
                        F128::zero()
                    );
                }
            }
        }
    }

    // keep: (e) the carryless identity detects changes to either product half
    #[test]
    fn carryless_identity_against_zbc_polynomial_product() {
        let relation = RecordCheck::cl_identity(0).unwrap();
        let mut words = vec![0_u64, 1, u64::MAX, 1 << 63];
        let mut seed = 0x0123_4567_89ab_cdef_u64;
        for _ in 0..32 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            words.push(seed);
        }
        for &a in &words {
            for &b in &words {
                // Polynomial convolution is independent of F128 multiplication.
                let mut product = 0_u128;
                for bit in 0..64 {
                    if b & (1 << bit) != 0 {
                        product ^= u128::from(a) << bit;
                    }
                }
                let lo = F128::from_raw(product & u128::from(u64::MAX));
                let hi = F128::from_raw(product >> 64);
                let a = F128::from_raw(u128::from(a));
                let b = F128::from_raw(u128::from(b));
                let eq = F128::from_raw(0x00ab_cdef);
                assert_eq!(
                    relation.evaluate(&[eq, a, b, lo, hi]).unwrap(),
                    F128::zero()
                );
                for bit in 0..64 {
                    let delta = F128::from_raw(1 << bit);
                    assert_ne!(
                        relation.evaluate(&[eq, a, b, lo + delta, hi]).unwrap(),
                        F128::zero()
                    );
                    assert_ne!(
                        relation.evaluate(&[eq, a, b, lo, hi + delta]).unwrap(),
                        F128::zero()
                    );
                }
            }
        }
    }
}
