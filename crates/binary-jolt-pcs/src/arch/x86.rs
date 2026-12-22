//! Fixed-factor products for bridge scaling and fused additive NTTs.

use core::arch::x86_64::*;
use core::mem::transmute;
use jolt_field::F128;

mod field;

macro_rules! dispatch {
    ($kernel:ident $(::<$($arg:ident),+>)? ($($input:expr),*)) => {{
        let vp = vector_clmul();
        // SAFETY: each branch checks the features of its target function.
        unsafe {
            if avx512() && vp && is_x86_feature_detected!("avx512bw") {
                if is_x86_feature_detected!("gfni") {
                    field::gfni::$kernel $(::<$($arg),+>)? ($($input),*)
                } else {
                    field::wide::$kernel $(::<$($arg),+>)? ($($input),*)
                }
            } else if is_x86_feature_detected!("avx2") && vp {
                field::vp::$kernel $(::<$($arg),+>)? ($($input),*)
            } else if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("pclmulqdq") {
                field::paired::$kernel $(::<$($arg),+>)? ($($input),*)
            } else {
                0
            }
        }
    }};
}

pub(super) mod merkle;

#[inline]
pub(super) fn avx512() -> bool {
    // An explicit AVX2 target keeps the narrower kernels even on a wider host.
    cfg!(target_feature = "avx512f")
        || (!cfg!(target_feature = "avx2") && is_x86_feature_detected!("avx512f"))
}

#[inline]
fn vector_clmul() -> bool {
    cfg!(target_feature = "vpclmulqdq")
        || (!cfg!(target_feature = "avx2") && is_x86_feature_detected!("vpclmulqdq"))
}

#[inline]
pub(crate) fn bridge_sums(
    rows: &[[u64; 4]],
    prev: &[[u64; 4]],
    partner: &[[u64; 4]],
    weights: &[[F128; 2]],
) -> Option<[F128; 4]> {
    if avx512() && vector_clmul() && is_x86_feature_detected!("avx512bw") {
        // SAFETY: checked AVX-512F, BW and VPCLMULQDQ above.
        Some(unsafe { field::wide::bridge_sums(rows, prev, partner, weights) })
    } else {
        None
    }
}

#[derive(Clone, Copy)]
pub(crate) struct PreparedFactor {
    raw: u128,
    cross: u64,
    shifted: u128,
}

impl PreparedFactor {
    #[inline]
    pub(crate) fn new(value: F128) -> Self {
        let raw = value.to_raw();
        let hi = raw >> 64;
        // x^64 t modulo x^128 + x^7 + x^2 + x + 1.
        let shifted = (raw << 64) ^ hi ^ (hi << 1) ^ (hi << 2) ^ (hi << 7);
        Self {
            raw,
            cross: (raw ^ hi) as u64,
            shifted,
        }
    }

    #[inline]
    fn value(self) -> F128 {
        F128::from_raw(self.raw)
    }

    #[inline]
    pub(crate) fn mul(self, rhs: F128) -> F128 {
        self.mul_add(F128::from_raw(0), rhs)
    }

    #[inline]
    pub(crate) fn mul_add(self, addend: F128, rhs: F128) -> F128 {
        if is_x86_feature_detected!("pclmulqdq") {
            // SAFETY: PCLMULQDQ is available.
            unsafe { scalar_add(addend, [(self, rhs)]) }
        } else {
            addend + self.value() * rhs
        }
    }

    #[inline]
    pub(crate) fn mul_add2(addend: F128, f0: Self, r0: F128, f1: Self, r1: F128) -> F128 {
        if is_x86_feature_detected!("pclmulqdq") {
            // SAFETY: PCLMULQDQ is available.
            unsafe { scalar_add(addend, [(f0, r0), (f1, r1)]) }
        } else {
            addend + f0.value() * r0 + f1.value() * r1
        }
    }

    #[inline]
    pub(crate) fn mul_add_slice(self, dst: &mut [F128], src: &[F128]) {
        let n = dst.len().min(src.len());
        let done = dispatch!(scale(&mut dst[..n], &src[..n], self));
        for (a, &b) in dst[done..].iter_mut().zip(&src[done..]) {
            *a = self.mul_add(*a, b);
        }
    }
}

// Splitting t and x^64 t into two limbs leaves only a 64-bit overflow.
// XOR the unreduced products before the single final reduction.
#[target_feature(enable = "pclmulqdq")]
#[inline]
fn scalar_add<const N: usize>(addend: F128, terms: [(PreparedFactor, F128); N]) -> F128 {
    // SAFETY: F128 is transparent over u128, with the same bit patterns as __m128i.
    unsafe {
        let mut low = transmute::<F128, __m128i>(addend);
        let mut mid = _mm_setzero_si128();
        for (f, rhs) in terms {
            let t = transmute::<u128, __m128i>(f.raw);
            let u = transmute::<u128, __m128i>(f.shifted);
            let x = transmute::<F128, __m128i>(rhs);
            low = _mm_xor_si128(
                low,
                _mm_xor_si128(
                    _mm_clmulepi64_si128::<0>(x, t),
                    _mm_clmulepi64_si128::<1>(x, u),
                ),
            );
            mid = _mm_xor_si128(
                mid,
                _mm_xor_si128(
                    _mm_clmulepi64_si128::<16>(x, t),
                    _mm_clmulepi64_si128::<17>(x, u),
                ),
            );
        }
        let tail = _mm_clmulepi64_si128::<1>(mid, _mm_cvtsi64_si128(0x87));
        transmute::<__m128i, F128>(_mm_xor_si128(
            low,
            _mm_xor_si128(_mm_slli_si128::<8>(mid), tail),
        ))
    }
}

#[inline]
pub(super) fn butterfly<const TRANSPOSE: bool, const WORD: bool>(
    top: &mut [F128],
    bot: &mut [F128],
    value: F128,
) -> usize {
    let n = top.len().min(bot.len());
    if n < 2 {
        return 0;
    }
    let t = PreparedFactor::new(value);
    dispatch!(butterfly::<TRANSPOSE, WORD>(
        &mut top[..n],
        &mut bot[..n],
        t
    ))
}

#[inline]
pub(super) fn radix4<const WORD: bool>(
    block: &mut [F128],
    stride: usize,
    twiddles: [F128; 3],
) -> bool {
    if stride < 4 || !stride.is_multiple_of(4) {
        return false;
    }
    let t = twiddles.map(PreparedFactor::new);
    let done = dispatch!(radix4::<WORD>(block, stride, t));
    done == stride
}

pub(super) fn radix8(block: &mut [F128], stride: usize, twiddles: [F128; 4]) {
    assert!(stride <= block.len() / 8);
    let t = twiddles.map(PreparedFactor::new);
    let done = dispatch!(radix8(block, stride, t));
    for i in done..stride {
        let mut pair = |x: usize, y: usize, factor: Option<PreparedFactor>| {
            let a = x * stride + i;
            let b = y * stride + i;
            if let Some(f) = factor {
                block[a] = f.mul_add(block[a], block[b]);
            }
            let top = block[a];
            block[b] += top;
        };
        for j in 0..4 {
            pair(j, j + 4, None);
        }
        for j in 0..2 {
            pair(j, j + 2, None);
            pair(j + 4, j + 6, Some(t[0]));
        }
        pair(0, 1, None);
        for (j, &factor) in t.iter().enumerate().skip(1) {
            pair(2 * j, 2 * j + 1, Some(factor));
        }
    }
}

#[cfg(test)]
mod tests;
