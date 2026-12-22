//! Small rows use the same field layout as long scans. Counting builds
//! retain the instrumented field operations.
use jolt_field::{Accumulator, F128Accumulator, F128};

#[cfg(all(target_arch = "x86_64", not(feature = "binary-mul-count")))]
#[expect(
    unsafe_code,
    reason = "feature-checked x86 intrinsics and register conversions"
)]
mod x86;

#[cfg(all(target_arch = "x86_64", not(feature = "binary-mul-count")))]
const ZERO: F128 = F128::from_raw(0);
type Row = [F128; 4];

/// Multiply by x while keeping both limbs and the carry in NEON registers.
#[cfg(all(
    target_arch = "aarch64",
    target_feature = "aes",
    not(feature = "binary-mul-count")
))]
#[inline(always)]
#[expect(unsafe_code, reason = "NEON lane operations on polynomial bits")]
pub(crate) fn double(value: F128) -> F128 {
    use std::arch::aarch64::{
        vandq_u64, veorq_u64, vextq_u64, vreinterpretq_p128_u64, vreinterpretq_s64_u64,
        vreinterpretq_u64_p128, vreinterpretq_u64_s64, vshlq_n_u64, vshrq_n_s64,
    };
    const REDUCTION: u128 = F128::from_raw(1 << 127).mul_x().to_raw();
    // SAFETY: AArch64 with AES supports these NEON operations and polynomial conversions.
    unsafe {
        let v = vreinterpretq_u64_p128(value.to_raw());
        let signs = vreinterpretq_u64_s64(vshrq_n_s64::<63>(vreinterpretq_s64_u64(v)));
        // The low limb carries into bit 64, the high limb contributes x^128 mod p.
        let carries = vandq_u64(
            vextq_u64::<1>(signs, signs),
            vreinterpretq_u64_p128((1 << 64) | REDUCTION),
        );
        F128::from_raw(vreinterpretq_p128_u64(veorq_u64(
            vshlq_n_u64::<1>(v),
            carries,
        )))
    }
}

#[cfg(not(all(
    target_arch = "aarch64",
    target_feature = "aes",
    not(feature = "binary-mul-count")
)))]
#[inline(always)]
pub(crate) fn double(value: F128) -> F128 {
    value.mul_x()
}

macro_rules! accelerated {
    ($operation:ident($($arg:expr),*)) => {
        #[cfg(all(target_arch = "x86_64", not(feature = "binary-mul-count")))]
        if let Some(value) = x86::$operation($($arg),*) {
            return value;
        }
    };
}

#[inline(always)]
pub(crate) fn mul(a: Row, b: Row) -> Row {
    accelerated!(mul(a, b));
    std::array::from_fn(|i| a[i] * b[i])
}

#[cfg(all(target_arch = "x86_64", not(feature = "binary-mul-count")))]
#[inline(always)]
pub(crate) fn mul_x(a: Row) -> Row {
    accelerated!(mul_x(a));
    a.map(F128::mul_x)
}

#[cfg(all(target_arch = "x86_64", not(feature = "binary-mul-count")))]
#[inline(always)]
pub(crate) fn mul_word(a: Row, b: [u64; 4]) -> Row {
    accelerated!(mul_word(a, b));
    std::array::from_fn(|i| a[i] * F128::from_raw(b[i].into()))
}

#[inline(always)]
pub(crate) fn xor<const N: usize>(a: [F128; N], b: [F128; N]) -> [F128; N] {
    // A single row XOR must inline even in builds without compile-time CLMUL.
    #[cfg(all(target_arch = "x86_64", not(feature = "binary-mul-count")))]
    if !cfg!(target_feature = "avx512f") {
        return std::array::from_fn(|i| F128::from_raw(a[i].to_raw() ^ b[i].to_raw()));
    }
    accelerated!(xor(a, b));
    std::array::from_fn(|i| a[i] + b[i])
}

#[inline(always)]
pub(crate) fn bind<const N: usize>(low: [F128; N], high: [F128; N], r: F128) -> [F128; N] {
    accelerated!(bind(low, high, r));
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    {
        let (mut top, mut bot) = (high, low);
        F128::transpose_butterfly_assign(&mut top, &mut bot, r);
        bot
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
    std::array::from_fn(|i| low[i] + r * (low[i] + high[i]))
}

#[inline]
pub(crate) fn split(low: &mut [F128], high: &mut [F128], r: F128) {
    accelerated!(split(low, high, r));
    F128::butterfly_assign(high, low, r);
}

#[inline]
pub(crate) fn scale(out: &mut [F128], input: &[F128], r: F128) {
    accelerated!(scale(out, input, r));
    for (dst, &v) in out.iter_mut().zip(input) {
        *dst = v * r;
    }
}

#[inline]
pub(crate) fn fold_to(out: &mut [F128], input: &[F128], r: F128) {
    assert_eq!(out.len(), input.len() / 2);
    accelerated!(fold_to(out, input, r));
    for (dst, &[x, y]) in out.iter_mut().zip(input.as_chunks::<2>().0) {
        *dst = if x == y { x } else { x + r * (x + y) };
    }
}

#[inline]
pub(crate) fn fold(values: &mut [F128], r: F128) {
    accelerated!(fold(values, r));
    F128::fold_adjacent_assign(values, r);
}

#[inline]
pub(crate) fn xor_assign(out: &mut [F128], input: &[F128]) {
    accelerated!(xor_assign(out, input));
    for (dst, &v) in out.iter_mut().zip(input) {
        *dst += v;
    }
}

#[inline]
pub(crate) fn combine<const N: usize>(out: &mut [F128], columns: [(&[F128], F128); N]) {
    accelerated!(combine(out, columns));
    for (i, v) in out.iter_mut().enumerate() {
        let mut sum = F128Accumulator::default();
        for (values, c) in columns {
            sum.fmadd(c, values[i]);
        }
        *v = sum.reduce();
    }
}

#[inline]
pub(crate) fn dot(a: &[F128], b: &[F128]) -> F128 {
    accelerated!(dot(a, b));
    let mut sum = F128Accumulator::default();
    for (&a, &b) in a.iter().zip(b) {
        sum.fmadd(a, b);
    }
    sum.reduce()
}

#[cfg(all(target_arch = "x86_64", not(feature = "binary-mul-count")))]
pub(crate) use x86::{delta_sums, marginals, pair_sums, residuals, Sums};

#[cfg(not(all(target_arch = "x86_64", not(feature = "binary-mul-count"))))]
#[derive(Clone, Copy, Default)]
pub(crate) struct Sums([F128Accumulator; 4]);

#[cfg(not(all(target_arch = "x86_64", not(feature = "binary-mul-count"))))]
impl Sums {
    #[inline(always)]
    pub(crate) fn fmadd<const N: usize>(&mut self, a: Row, b: Row) {
        for i in 0..N {
            self.0[i].fmadd(a[i], b[i]);
        }
    }

    #[inline]
    pub(crate) fn reduce(self) -> Row {
        self.0.map(Accumulator::reduce)
    }
}
