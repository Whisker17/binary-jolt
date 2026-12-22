use super::{FullTwiddle, MODULUS128};
use core::arch::x86_64::{
    __m128i, _mm_clmulepi64_si128, _mm_cvtsi64_si128, _mm_loadu_si128, _mm_set_epi64x,
    _mm_shuffle_epi32, _mm_slli_epi64, _mm_slli_si128, _mm_srli_epi64, _mm_srli_si128,
    _mm_storeu_si128, _mm_xor_si128,
};
use jolt_field::F128;

#[inline(always)]
unsafe fn mul_add_word_sse(
    addend: __m128i,
    rhs: __m128i,
    word_vec: __m128i,
    mod_vec: __m128i,
) -> __m128i {
    // SAFETY: the module requires PCLMULQDQ and SSE2 is baseline on x86-64.
    let low = _mm_clmulepi64_si128::<0x00>(rhs, word_vec);
    let mid = _mm_clmulepi64_si128::<0x01>(rhs, word_vec);
    let tail = _mm_clmulepi64_si128::<0x01>(mid, mod_vec);
    let mid_hi = _mm_slli_si128::<8>(mid);
    _mm_xor_si128(_mm_xor_si128(addend, low), _mm_xor_si128(mid_hi, tail))
}

/// Karatsuba 3-pclmulqdq multiply-add with hoisted `t_cross = t_lo ^ t_hi`
/// and shift-XOR reduction modulo `x^128 + x^7 + x^2 + x + 1`.
#[inline(always)]
unsafe fn mul_add_karatsuba_sse(
    addend: __m128i,
    rhs: __m128i,
    t_vec: __m128i,
    t_cross: __m128i,
) -> __m128i {
    // SAFETY: the module requires PCLMULQDQ and SSE2 is baseline on x86-64.
    let t0 = _mm_clmulepi64_si128::<0x00>(rhs, t_vec);
    let t2 = _mm_clmulepi64_si128::<0x11>(rhs, t_vec);
    let rhs_sum = _mm_xor_si128(rhs, _mm_shuffle_epi32::<0x4e>(rhs));
    let t1 = _mm_xor_si128(
        _mm_clmulepi64_si128::<0x00>(rhs_sum, t_cross),
        _mm_xor_si128(t0, t2),
    );
    let low = _mm_xor_si128(t0, _mm_slli_si128::<8>(t1));
    let high = _mm_xor_si128(t2, _mm_srli_si128::<8>(t1));
    let carry = _mm_xor_si128(
        _mm_xor_si128(_mm_srli_epi64::<63>(high), _mm_srli_epi64::<62>(high)),
        _mm_srli_epi64::<57>(high),
    );
    let first = _mm_xor_si128(
        _mm_xor_si128(high, _mm_slli_epi64::<1>(high)),
        _mm_xor_si128(
            _mm_xor_si128(_mm_slli_epi64::<2>(high), _mm_slli_epi64::<7>(high)),
            _mm_slli_si128::<8>(carry),
        ),
    );
    let overflow = _mm_srli_si128::<8>(carry);
    let second = _mm_xor_si128(
        _mm_xor_si128(overflow, _mm_slli_epi64::<1>(overflow)),
        _mm_xor_si128(_mm_slli_epi64::<2>(overflow), _mm_slli_epi64::<7>(overflow)),
    );
    _mm_xor_si128(addend, _mm_xor_si128(low, _mm_xor_si128(first, second)))
}

#[inline]
pub(super) fn butterfly_word(top: &mut [F128], bot: &mut [F128], word: u64) {
    let n = top.len().min(bot.len());
    let top_ptr = top.as_mut_ptr().cast::<__m128i>();
    let bot_ptr = bot.as_mut_ptr().cast::<__m128i>();
    // SAFETY: cfg enables `pclmulqdq`; `top` and `bot` are disjoint `&mut` slices of >= `n`.
    unsafe {
        let word_vec = _mm_cvtsi64_si128(word as i64);
        let mod_vec = _mm_cvtsi64_si128(MODULUS128 as i64);
        let mut i = 0usize;
        while i + 2 <= n {
            let a0 = _mm_loadu_si128(top_ptr.add(i));
            let b0 = _mm_loadu_si128(bot_ptr.add(i));
            let a1 = _mm_loadu_si128(top_ptr.add(i + 1));
            let b1 = _mm_loadu_si128(bot_ptr.add(i + 1));
            let t0 = mul_add_word_sse(a0, b0, word_vec, mod_vec);
            let t1 = mul_add_word_sse(a1, b1, word_vec, mod_vec);
            _mm_storeu_si128(top_ptr.add(i), t0);
            _mm_storeu_si128(bot_ptr.add(i), _mm_xor_si128(b0, t0));
            _mm_storeu_si128(top_ptr.add(i + 1), t1);
            _mm_storeu_si128(bot_ptr.add(i + 1), _mm_xor_si128(b1, t1));
            i += 2;
        }
        if i < n {
            let a = _mm_loadu_si128(top_ptr.add(i));
            let b = _mm_loadu_si128(bot_ptr.add(i));
            let t = mul_add_word_sse(a, b, word_vec, mod_vec);
            _mm_storeu_si128(top_ptr.add(i), t);
            _mm_storeu_si128(bot_ptr.add(i), _mm_xor_si128(b, t));
        }
    }
}

#[inline]
pub(super) fn transpose_butterfly_word(top: &mut [F128], bot: &mut [F128], word: u64) {
    let n = top.len().min(bot.len());
    let top_ptr = top.as_mut_ptr().cast::<__m128i>();
    let bot_ptr = bot.as_mut_ptr().cast::<__m128i>();
    // SAFETY: cfg enables `pclmulqdq`; `top` and `bot` are disjoint `&mut` slices of >= `n`.
    unsafe {
        let word_vec = _mm_cvtsi64_si128(word as i64);
        let mod_vec = _mm_cvtsi64_si128(MODULUS128 as i64);
        let mut i = 0usize;
        while i + 2 <= n {
            let a0 = _mm_loadu_si128(top_ptr.add(i));
            let b0 = _mm_loadu_si128(bot_ptr.add(i));
            let a1 = _mm_loadu_si128(top_ptr.add(i + 1));
            let b1 = _mm_loadu_si128(bot_ptr.add(i + 1));
            let na0 = _mm_xor_si128(a0, b0);
            let na1 = _mm_xor_si128(a1, b1);
            let nb0 = mul_add_word_sse(b0, na0, word_vec, mod_vec);
            let nb1 = mul_add_word_sse(b1, na1, word_vec, mod_vec);
            _mm_storeu_si128(top_ptr.add(i), na0);
            _mm_storeu_si128(bot_ptr.add(i), nb0);
            _mm_storeu_si128(top_ptr.add(i + 1), na1);
            _mm_storeu_si128(bot_ptr.add(i + 1), nb1);
            i += 2;
        }
        if i < n {
            let a = _mm_loadu_si128(top_ptr.add(i));
            let b = _mm_loadu_si128(bot_ptr.add(i));
            let na = _mm_xor_si128(a, b);
            let nb = mul_add_word_sse(b, na, word_vec, mod_vec);
            _mm_storeu_si128(top_ptr.add(i), na);
            _mm_storeu_si128(bot_ptr.add(i), nb);
        }
    }
}

#[inline]
pub(super) fn butterfly_full(top: &mut [F128], bot: &mut [F128], full: FullTwiddle) {
    let n = top.len().min(bot.len());
    let top_ptr = top.as_mut_ptr().cast::<__m128i>();
    let bot_ptr = bot.as_mut_ptr().cast::<__m128i>();
    // SAFETY: cfg enables `pclmulqdq`; `top` and `bot` are disjoint `&mut` slices of >= `n`.
    unsafe {
        let t_vec = _mm_set_epi64x((full.raw >> 64) as i64, full.raw as i64);
        let t_cross = _mm_cvtsi64_si128(full.cross as i64);
        let mut i = 0usize;
        while i + 2 <= n {
            let a0 = _mm_loadu_si128(top_ptr.add(i));
            let b0 = _mm_loadu_si128(bot_ptr.add(i));
            let a1 = _mm_loadu_si128(top_ptr.add(i + 1));
            let b1 = _mm_loadu_si128(bot_ptr.add(i + 1));
            let t0 = mul_add_karatsuba_sse(a0, b0, t_vec, t_cross);
            let t1 = mul_add_karatsuba_sse(a1, b1, t_vec, t_cross);
            _mm_storeu_si128(top_ptr.add(i), t0);
            _mm_storeu_si128(bot_ptr.add(i), _mm_xor_si128(b0, t0));
            _mm_storeu_si128(top_ptr.add(i + 1), t1);
            _mm_storeu_si128(bot_ptr.add(i + 1), _mm_xor_si128(b1, t1));
            i += 2;
        }
        if i < n {
            let a = _mm_loadu_si128(top_ptr.add(i));
            let b = _mm_loadu_si128(bot_ptr.add(i));
            let t = mul_add_karatsuba_sse(a, b, t_vec, t_cross);
            _mm_storeu_si128(top_ptr.add(i), t);
            _mm_storeu_si128(bot_ptr.add(i), _mm_xor_si128(b, t));
        }
    }
}

#[inline]
pub(super) fn transpose_butterfly_full(top: &mut [F128], bot: &mut [F128], full: FullTwiddle) {
    let n = top.len().min(bot.len());
    let top_ptr = top.as_mut_ptr().cast::<__m128i>();
    let bot_ptr = bot.as_mut_ptr().cast::<__m128i>();
    // SAFETY: cfg enables `pclmulqdq`; `top` and `bot` are disjoint `&mut` slices of >= `n`.
    unsafe {
        let t_vec = _mm_set_epi64x((full.raw >> 64) as i64, full.raw as i64);
        let t_cross = _mm_cvtsi64_si128(full.cross as i64);
        let mut i = 0usize;
        while i + 2 <= n {
            let a0 = _mm_loadu_si128(top_ptr.add(i));
            let b0 = _mm_loadu_si128(bot_ptr.add(i));
            let a1 = _mm_loadu_si128(top_ptr.add(i + 1));
            let b1 = _mm_loadu_si128(bot_ptr.add(i + 1));
            let na0 = _mm_xor_si128(a0, b0);
            let na1 = _mm_xor_si128(a1, b1);
            let nb0 = mul_add_karatsuba_sse(b0, na0, t_vec, t_cross);
            let nb1 = mul_add_karatsuba_sse(b1, na1, t_vec, t_cross);
            _mm_storeu_si128(top_ptr.add(i), na0);
            _mm_storeu_si128(bot_ptr.add(i), nb0);
            _mm_storeu_si128(top_ptr.add(i + 1), na1);
            _mm_storeu_si128(bot_ptr.add(i + 1), nb1);
            i += 2;
        }
        if i < n {
            let a = _mm_loadu_si128(top_ptr.add(i));
            let b = _mm_loadu_si128(bot_ptr.add(i));
            let na = _mm_xor_si128(a, b);
            let nb = mul_add_karatsuba_sse(b, na, t_vec, t_cross);
            _mm_storeu_si128(top_ptr.add(i), na);
            _mm_storeu_si128(bot_ptr.add(i), nb);
        }
    }
}
