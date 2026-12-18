use jolt_field::F128;
#[cfg(all(
    target_arch = "riscv64",
    feature = "xgf128",
    not(feature = "binary-mul-count")
))]
use jolt_platform::gf128::{self, Gf128};

#[inline]
pub(crate) fn add_product(accumulator: F128, left: F128, right: F128) -> F128 {
    #[cfg(all(
        target_arch = "riscv64",
        feature = "xgf128",
        not(feature = "binary-mul-count")
    ))]
    {
        F128::from_raw(
            gf128::mul_add(
                Gf128::from_raw(accumulator.to_raw()),
                Gf128::from_raw(left.to_raw()),
                Gf128::from_raw(right.to_raw()),
            )
            .to_raw(),
        )
    }
    #[cfg(not(all(
        target_arch = "riscv64",
        feature = "xgf128",
        not(feature = "binary-mul-count")
    )))]
    {
        accumulator + left * right
    }
}

#[inline]
pub(crate) fn horner_step(accumulator: F128, factor: F128, addend: F128) -> F128 {
    #[cfg(all(
        target_arch = "riscv64",
        feature = "xgf128",
        not(feature = "binary-mul-count")
    ))]
    {
        F128::from_raw(
            gf128::horner(
                Gf128::from_raw(accumulator.to_raw()),
                Gf128::from_raw(factor.to_raw()),
                Gf128::from_raw(addend.to_raw()),
            )
            .to_raw(),
        )
    }
    #[cfg(not(all(
        target_arch = "riscv64",
        feature = "xgf128",
        not(feature = "binary-mul-count")
    )))]
    {
        accumulator * factor + addend
    }
}

#[inline]
pub(crate) fn dot(weights: &[F128], columns: &[F128]) -> F128 {
    #[cfg(all(
        target_arch = "riscv64",
        target_endian = "little",
        feature = "xgf128",
        not(feature = "binary-mul-count")
    ))]
    {
        use jolt_platform::gf128::dot;
        F128::from_raw(dot(F128::as_raw_slice(weights), F128::as_raw_slice(columns)).to_raw())
    }
    #[cfg(not(all(
        target_arch = "riscv64",
        target_endian = "little",
        feature = "xgf128",
        not(feature = "binary-mul-count")
    )))]
    {
        weights
            .iter()
            .zip(columns)
            .fold(F128::default(), |sum, (&weight, &value)| {
                add_product(sum, weight, value)
            })
    }
}
