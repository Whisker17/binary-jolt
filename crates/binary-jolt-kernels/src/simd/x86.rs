use super::{Row, F128, ZERO};
use std::arch::x86_64::*;
use std::mem::transmute;

mod kernels;
#[cfg(test)]
mod tests;

// The three polynomials multiply 1, x^64 and x^128 respectively. Keeping
// them separate saves both lane shifts until the end of an equality block.
#[derive(Clone, Copy, Default)]
pub(crate) struct Sums([Row; 3]);

#[inline(always)]
fn wide() -> bool {
    is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("vpclmulqdq")
}

#[inline(always)]
fn narrow() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("pclmulqdq")
}

// is_x86_feature_detected! folds to true for features enabled at compile time.
macro_rules! dispatch {
    ($width:expr, $name:ident $(::<$n:ident>)? ($($arg:expr),*)) => {{
        // SAFETY: each branch checks the complete target-feature set of its
        // backend. Loads and stores use fixed-size arrays with no alignment requirement.
        unsafe {
            if $width >= 4 && wide() {
                if is_x86_feature_detected!("gfni") {
                    Some(gfni::$name $(::<$n>)? ($($arg),*))
                } else {
                    Some(avx512::$name $(::<$n>)? ($($arg),*))
                }
            } else if narrow() {
                if is_x86_feature_detected!("vpclmulqdq") {
                    Some(vp256::$name $(::<$n>)? ($($arg),*))
                } else {
                    Some(avx2::$name $(::<$n>)? ($($arg),*))
                }
            } else {
                None
            }
        }
    }};
}

macro_rules! entry {
    ($name:ident $(<const $n:ident: usize>)? ($($arg:ident: $ty:ty),*) -> $result:ty, $width:expr) => {
        #[inline(always)]
        pub(crate) fn $name $(<const $n: usize>)? ($($arg: $ty),*) -> Option<$result> {
            dispatch!($width, $name $(::<$n>)? ($($arg),*))
        }
    };
}
entry!(mul(a: Row, b: Row) -> Row, 4);
entry!(mul_x(a: Row) -> Row, 4);
entry!(mul_word(a: Row, b: [u64; 4]) -> Row, 4);
entry!(xor<const N: usize>(a: [F128; N], b: [F128; N]) -> [F128; N], N);
entry!(bind<const N: usize>(a: [F128; N], b: [F128; N], r: F128) -> [F128; N], N);
entry!(
    fold_to(out: &mut [F128], input: &[F128], r: F128) -> (),
    out.len()
);
entry!(fold(values: &mut [F128], r: F128) -> (), values.len() / 2);
entry!(
    scale(out: &mut [F128], input: &[F128], r: F128) -> (),
    out.len()
);
entry!(
    split(low: &mut [F128], high: &mut [F128], r: F128) -> (),
    low.len()
);
entry!(
    xor_assign(out: &mut [F128], input: &[F128]) -> (),
    out.len()
);
entry!(combine<const N: usize>(out: &mut [F128], columns: [(&[F128], F128); N]) -> (), out.len());
entry!(marginals<const N: usize>(buckets: &[F128]) -> [F128; N], buckets.len());
entry!(dot(a: &[F128], b: &[F128]) -> F128, a.len());
entry!(delta_sums<const N: usize>(values: &[F128], weights: [&[F128]; N]) -> [F128; N], values.len()/2);

#[inline]
pub(crate) fn pair_sums<const ONE: bool>(a: &[F128], b: &[F128]) -> Option<[F128; 3]> {
    dispatch!(a.len() / 2, pair_sums::<ONE>(a, b))
}

#[inline]
pub(crate) fn residuals<const ONE: bool>(
    a: &[[F128; 2]],
    b: &[[F128; 2]],
    c: &[[F128; 2]],
    weights: &[F128],
) -> Option<[F128; 3]> {
    dispatch!(weights.len(), residuals::<ONE>(a, b, c, weights))
}

impl Sums {
    #[inline(always)]
    pub(crate) fn fmadd<const N: usize>(&mut self, a: Row, b: Row) {
        const { assert!(N == 2 || N == 4) };
        if dispatch!(N, fmadd::<N>(self, a, b)).is_none() {
            for i in 0..N {
                self.0[0][i] += a[i] * b[i];
            }
        }
    }

    #[inline]
    pub(crate) fn reduce(self) -> Row {
        dispatch!(4, finish(self)).unwrap_or(self.0[0])
    }
}

#[target_feature(enable = "avx2,pclmulqdq")]
#[inline]
fn paired<const IMM: i32>(a: __m256i, b: __m256i) -> __m256i {
    let low = _mm_clmulepi64_si128::<IMM>(_mm256_castsi256_si128(a), _mm256_castsi256_si128(b));
    let high = _mm_clmulepi64_si128::<IMM>(
        _mm256_extracti128_si256::<1>(a),
        _mm256_extracti128_si256::<1>(b),
    );
    _mm256_set_m128i(high, low)
}

// GFNI row 7-i holds the input-bit mask for output bit i. The last byte
// carries beyond x^127, requiring a second multiplication by x^7+x^2+x+1.
const fn matrix(overflow: bool, shift: u32) -> i64 {
    let mut m = 0u64;
    let mut bit = 0;
    while bit < 8 {
        let image = if overflow {
            (0x87u64 << bit) >> 8
        } else {
            1 << bit
        };
        let image = image ^ (image << 1) ^ (image << 2) ^ (image << 7);
        let mut row = 0;
        while row < 8 {
            m |= ((image >> (shift + row)) & 1) << (8 * (7 - row) + bit);
            row += 1;
        }
        bit += 1;
    }
    m as i64
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,vpclmulqdq,gfni")]
#[inline]
fn affine(low: __m512i, high: __m512i) -> __m512i {
    const LO: i64 = matrix(false, 0);
    const HI: i64 = matrix(false, 8);
    const O0: i64 = matrix(true, 0);
    const O1: i64 = matrix(true, 8);
    let head = _mm512_gf2p8affine_epi64_epi8::<0>(high, _mm512_set1_epi64(LO));
    let carry = _mm512_gf2p8affine_epi64_epi8::<0>(high, _mm512_set1_epi64(HI));
    let last = _mm512_srli_epi64::<56>(_mm512_shuffle_epi32::<0xee>(high));
    let tail =
        _mm512_gf2p8affine_epi64_epi8::<0>(last, _mm512_set_epi64(O1, O0, O1, O0, O1, O0, O1, O0));
    let wrap = _mm512_unpacklo_epi8(tail, _mm512_bsrli_epi128::<8>(tail));
    _mm512_ternarylogic_epi64::<0x96>(
        _mm512_xor_si512(low, head),
        _mm512_bslli_epi128::<1>(carry),
        wrap,
    )
}

#[target_feature(enable = "avx2")]
#[inline]
fn xor3_256(a: __m256i, b: __m256i, c: __m256i) -> __m256i {
    _mm256_xor_si256(a, _mm256_xor_si256(b, c))
}

#[target_feature(enable = "avx512f")]
#[inline]
fn xor3_512(a: __m512i, b: __m512i, c: __m512i) -> __m512i {
    _mm512_ternarylogic_epi64::<0x96>(a, b, c)
}

macro_rules! fold_high {
    (shifts, $low:expr, $high:expr) => {{
        let carries = xor3(shr::<63>($high), shr::<62>($high), shr::<57>($high));
        xor3(
            $low,
            taps($high),
            add(left::<8>(carries), taps(right::<8>(carries))),
        )
    }};
    (affine, $low:expr, $high:expr) => {
        affine($low, $high)
    };
}

macro_rules! narrow_backend {
    ($module:ident, $features:literal, $clmul:ident) => {
        mod $module {
            use super::*;
            use super::{xor3_256 as xor3, $clmul as clmul};
            use std::arch::x86_64::{
                _mm256_shuffle_epi32 as shuffle, _mm256_slli_epi64 as shl,
                _mm256_slli_si256 as left, _mm256_srli_epi64 as shr, _mm256_srli_si256 as right,
                _mm256_xor_si256 as add,
            };
            kernels::implement!($features, __m256i, 2, shifts);
        }
    };
}

macro_rules! wide_backend {
    ($module:ident, $features:literal, $reduce:ident) => {
        mod $module {
            use super::xor3_512 as xor3;
            use super::*;
            use std::arch::x86_64::{
                _mm512_bslli_epi128 as left, _mm512_bsrli_epi128 as right,
                _mm512_clmulepi64_epi128 as clmul, _mm512_shuffle_epi32 as shuffle,
                _mm512_slli_epi64 as shl, _mm512_srli_epi64 as shr, _mm512_xor_si512 as add,
            };
            kernels::implement!($features, __m512i, 4, $reduce);
        }
    };
}

narrow_backend!(avx2, "avx2,pclmulqdq", paired);
narrow_backend!(vp256, "avx2,pclmulqdq,vpclmulqdq", _mm256_clmulepi64_epi128);
wide_backend!(avx512, "avx512f,avx512bw,avx512vl,vpclmulqdq", shifts);
wide_backend!(gfni, "avx512f,avx512bw,avx512vl,vpclmulqdq,gfni", affine);
