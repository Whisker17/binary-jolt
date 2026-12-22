//! Transpose between contiguous leaves and Keccak's word-major lanes.

use binary_jolt_verifier::whir::merkle::Digest;
use core::arch::x86_64::*;

#[target_feature(enable = "avx2")]
#[inline]
fn transpose4([a, b, c, d]: [__m256i; 4]) -> [__m256i; 4] {
    let ac = _mm256_unpacklo_epi64(a, b);
    let bd = _mm256_unpackhi_epi64(a, b);
    let eg = _mm256_unpacklo_epi64(c, d);
    let fh = _mm256_unpackhi_epi64(c, d);
    [
        _mm256_permute2x128_si256::<0x20>(ac, eg),
        _mm256_permute2x128_si256::<0x20>(bd, fh),
        _mm256_permute2x128_si256::<0x31>(ac, eg),
        _mm256_permute2x128_si256::<0x31>(bd, fh),
    ]
}

#[target_feature(enable = "avx512f")]
#[inline]
fn transpose8(a: &[__m512i; 8]) -> [__m512i; 8] {
    let mut v = *a;
    for i in [0, 2, 4, 6] {
        v[i] = _mm512_unpacklo_epi64(a[i], a[i + 1]);
        v[i + 1] = _mm512_unpackhi_epi64(a[i], a[i + 1]);
    }
    let mut w = v;
    for i in [0, 1, 4, 5] {
        w[i] = _mm512_shuffle_i64x2::<0x88>(v[i], v[i + 2]);
        w[i + 2] = _mm512_shuffle_i64x2::<0xdd>(v[i], v[i + 2]);
    }
    for i in 0..4 {
        v[i] = _mm512_shuffle_i64x2::<0x88>(w[i], w[i + 4]);
        v[i + 4] = _mm512_shuffle_i64x2::<0xdd>(w[i], w[i + 4]);
    }
    v
}

#[target_feature(enable = "avx512f")]
#[inline]
fn absorb8(state: &mut [[u64; 8]], data: &[u8], stride: usize) {
    let mut p = data.as_ptr();
    for chunk in state.chunks_mut(8) {
        let mask = ((1u16 << chunk.len()) - 1) as u8;
        // SAFETY: absorb checked all eight leaves. The mask excludes bytes
        // beyond the last complete word of this rate or tail.
        unsafe {
            let lanes =
                std::array::from_fn(|i| _mm512_maskz_loadu_epi64(mask, p.add(i * stride).cast()));
            for (dst, x) in chunk.iter_mut().zip(transpose8(&lanes)) {
                let v = _mm512_loadu_si512(dst.as_ptr().cast());
                _mm512_storeu_si512(dst.as_mut_ptr().cast(), _mm512_xor_si512(v, x));
            }
            p = p.add(chunk.len() * 8);
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
fn absorb4(state: &mut [[u64; 4]], data: &[u8], stride: usize) {
    let mut p = data.as_ptr();
    for chunk in state.chunks_mut(4) {
        // SAFETY: absorb checked all four leaves. Only valid words are enabled.
        unsafe {
            let n = chunk.len() as i64;
            let mask = _mm256_cmpgt_epi64(_mm256_set1_epi64x(n), _mm256_setr_epi64x(0, 1, 2, 3));
            let lanes =
                std::array::from_fn(|i| _mm256_maskload_epi64(p.add(i * stride).cast(), mask));
            for (dst, x) in chunk.iter_mut().zip(transpose4(lanes)) {
                let v = _mm256_loadu_si256(dst.as_ptr().cast());
                _mm256_storeu_si256(dst.as_mut_ptr().cast(), _mm256_xor_si256(v, x));
            }
            p = p.add(chunk.len() * 8);
        }
    }
}

#[inline]
pub(in crate::arch) fn absorb<const W: usize>(
    state: &mut [[u64; W]; 25],
    data: &[u8],
    group: usize,
    len: usize,
    offset: usize,
    words: usize,
) -> bool {
    let Some(group_bytes) = W.checked_mul(len) else {
        return false;
    };
    let Some(start) = group.checked_mul(group_bytes) else {
        return false;
    };
    let Some(end) = start.checked_add(group_bytes) else {
        return false;
    };
    let leaves = &data[start..end];
    assert!(offset <= len && words <= (len - offset) / 8 && words <= state.len());
    let input = &leaves[offset..];
    if W == 8 && super::avx512() {
        // SAFETY: the width check gives identical layouts, the CPU supports
        // AVX-512F and every leaf contains the requested words.
        unsafe {
            absorb8(
                state[..words].as_flattened_mut().as_chunks_mut::<8>().0,
                input,
                len,
            );
        }
    } else if W == 4 && is_x86_feature_detected!("avx2") {
        // SAFETY: as above for width four and AVX2.
        unsafe {
            absorb4(
                state[..words].as_flattened_mut().as_chunks_mut::<4>().0,
                input,
                len,
            );
        }
    } else {
        return false;
    }
    true
}

#[target_feature(enable = "avx2")]
#[inline]
fn squeeze4<const W: usize>(state: &[[u64; W]; 25], out: &mut [Digest; W]) {
    for lane in (0..W).step_by(4) {
        // SAFETY: squeeze dispatches only complete groups of four lanes.
        // Each digest holds exactly one vector.
        unsafe {
            let rows =
                std::array::from_fn(|i| _mm256_loadu_si256(state[i].as_ptr().add(lane).cast()));
            for (dst, v) in out[lane..].iter_mut().zip(transpose4(rows)) {
                _mm256_storeu_si256(dst.as_mut_ptr().cast(), v);
            }
        }
    }
}

#[target_feature(enable = "avx512f")]
#[inline]
fn squeeze8<const W: usize>(state: &[[u64; W]; 25], out: &mut [Digest; W]) {
    // SAFETY: squeeze checked W == 8. Each pair of output digests is 64 bytes.
    unsafe {
        let [a, b, c, d] = std::array::from_fn(|i| _mm512_loadu_si512(state[i].as_ptr().cast()));
        let lo = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
        let hi = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
        let even = _mm512_unpacklo_epi64(a, b);
        let odd = _mm512_unpackhi_epi64(a, b);
        let even2 = _mm512_unpacklo_epi64(c, d);
        let odd2 = _mm512_unpackhi_epi64(c, d);
        for (i, idx) in [lo, hi].into_iter().enumerate() {
            let e = _mm512_permutex2var_epi64(even, idx, even2);
            let o = _mm512_permutex2var_epi64(odd, idx, odd2);
            _mm512_storeu_si512(
                out.as_mut_ptr().add(4 * i).cast(),
                _mm512_shuffle_i64x2::<0x44>(e, o),
            );
            _mm512_storeu_si512(
                out.as_mut_ptr().add(4 * i + 2).cast(),
                _mm512_shuffle_i64x2::<0xee>(e, o),
            );
        }
    }
}

#[inline]
pub(in crate::arch) fn squeeze<const W: usize>(state: &[[u64; W]; 25]) -> Option<[Digest; W]> {
    let mut out = [[0; 32]; W];
    if W == 8 && super::avx512() {
        // SAFETY: width and AVX-512F checked above.
        unsafe {
            squeeze8(state, &mut out);
        }
    } else if W == 4 && is_x86_feature_detected!("avx2") {
        // SAFETY: width and AVX2 checked above.
        unsafe {
            squeeze4(state, &mut out);
        }
    } else {
        return None;
    }
    Some(out)
}
