use jolt_field::F128;

// Xgf128 and F128 both encode x^i in bit i and reduce modulo x^128 + x^7 + x^2 + x + 1.
#[inline]
pub(super) fn multiply(left: u128, right: u128) -> u128 {
    (F128::from_raw(left) * F128::from_raw(right)).to_raw()
}

#[cfg(test)]
mod tests {
    use super::multiply;

    #[test]
    fn gf128_polynomial_vectors() {
        assert_eq!(multiply(1 << 127, 2), 0x87);
        assert_eq!(
            multiply(1 << 127, 1 << 127),
            0xc000_0000_0000_0000_0000_0000_0000_1067
        );
        assert_eq!(
            multiply(
                0x0123_4567_89ab_cdef_fedc_ba98_7654_3210,
                0xfedc_ba98_7654_3210_0011_2233_4455_6677,
            ),
            0x4787_e91c_4686_e817_b3fe_f55c_cd3b_8b93,
        );
    }
}
