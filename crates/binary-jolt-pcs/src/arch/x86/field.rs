//! Each 128-bit sublane holds one polynomial in little-endian coefficient order.

use super::PreparedFactor;
use core::arch::x86_64::*;
use core::mem::transmute;
use jolt_field::F128;

#[target_feature(enable = "avx2,pclmulqdq")]
#[inline]
fn paired_product<const IMM: i32>(a: __m256i, b: __m256i) -> __m256i {
    let lo = _mm_clmulepi64_si128::<IMM>(_mm256_castsi256_si128(a), _mm256_castsi256_si128(b));
    let hi = _mm_clmulepi64_si128::<IMM>(
        _mm256_extracti128_si256::<1>(a),
        _mm256_extracti128_si256::<1>(b),
    );
    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi)
}

macro_rules! kernels {
    ($features:literal, $n:literal) => {
        #[inline]
        fn pack(x: [F128; $n]) -> V {
            // SAFETY: V consists of exactly $n little-endian F128 bit patterns.
            unsafe { transmute(x) }
        }

        #[inline]
        fn unpack(x: V) -> [F128; $n] {
            // SAFETY: F128 is transparent over u128 and accepts every bit pattern.
            unsafe { transmute(x) }
        }

        #[target_feature(enable = $features)]
        #[inline]
        pub(in crate::arch::x86) fn scale(
            dst: &mut [F128],
            src: &[F128],
            t: PreparedFactor,
        ) -> usize {
            let k = prepare(t);
            let (d, tail) = dst.as_chunks_mut::<{ 2 * $n }>();
            let (s, rest) = src.as_chunks::<{ 2 * $n }>();
            for (a, b) in d.iter_mut().zip(s) {
                let [a0, a1] = a.as_chunks_mut::<$n>().0 else {
                    unreachable!()
                };
                let [b0, b1] = b.as_chunks::<$n>().0 else {
                    unreachable!()
                };
                *a0 = unpack(madd::<false>(pack(*a0), pack(*b0), k));
                *a1 = unpack(madd::<false>(pack(*a1), pack(*b1), k));
            }
            if let (Some(a), Some(b)) = (tail.first_chunk_mut::<$n>(), rest.first_chunk::<$n>()) {
                *a = unpack(madd::<false>(pack(*a), pack(*b), k));
            }
            dst.len() / $n * $n
        }

        #[target_feature(enable = $features)]
        #[inline]
        pub(in crate::arch::x86) fn butterfly<const TRANSPOSE: bool, const WORD: bool>(
            top: &mut [F128],
            bot: &mut [F128],
            t: PreparedFactor,
        ) -> usize {
            let k = prepare(t);
            for (a, b) in top
                .as_chunks_mut::<$n>()
                .0
                .iter_mut()
                .zip(bot.as_chunks_mut::<$n>().0)
            {
                let (x, y) = (pack(*a), pack(*b));
                let (u, v) = if TRANSPOSE {
                    let u = xor(x, y);
                    (u, madd::<WORD>(y, u, k))
                } else {
                    let u = madd::<WORD>(x, y, k);
                    (u, xor(y, u))
                };
                *a = unpack(u);
                *b = unpack(v);
            }
            top.len() / $n * $n
        }

        #[target_feature(enable = $features)]
        #[inline]
        fn pair<const WORD: bool>(x: V, y: V, k: [V; 2]) -> (V, V) {
            let u = madd::<WORD>(x, y, k);
            (u, xor(y, u))
        }

        #[target_feature(enable = $features)]
        pub(in crate::arch::x86) fn radix4<const WORD: bool>(
            block: &mut [F128],
            stride: usize,
            t: [PreparedFactor; 3],
        ) -> usize {
            assert!(stride <= block.len() / 4);
            let [high, left, right] = [prepare(t[0]), prepare(t[1]), prepare(t[2])];
            let base = block.as_mut_ptr();
            for i in 0..stride / $n {
                // SAFETY: radix4 checked four disjoint rows of stride elements.
                // Every access covers a complete vector inside one row.
                unsafe {
                    let at = |r: usize| base.add(r * stride + i * $n).cast::<[F128; $n]>();
                    let get = |r| pack(at(r).read());
                    let (a, c) = pair::<false>(get(0), get(2), high);
                    let (b, d) = pair::<false>(get(1), get(3), high);
                    let (a, b) = pair::<WORD>(a, b, left);
                    let (c, d) = pair::<WORD>(c, d, right);
                    for (r, x) in [a, b, c, d].into_iter().enumerate() {
                        at(r).write(unpack(x));
                    }
                }
            }
            stride / $n * $n
        }

        #[target_feature(enable = $features)]
        pub(in crate::arch::x86) fn radix8(
            block: &mut [F128],
            stride: usize,
            t: [PreparedFactor; 4],
        ) -> usize {
            assert!(stride <= block.len() / 8);
            let [high, left, mid, right] =
                [prepare(t[0]), prepare(t[1]), prepare(t[2]), prepare(t[3])];
            let base = block.as_mut_ptr();
            for i in 0..stride / $n {
                // SAFETY: radix8 checked eight disjoint rows. Only the complete
                // vectors of each row are read and stored.
                unsafe {
                    let at = |r: usize| base.add(r * stride + i * $n).cast::<[F128; $n]>();
                    let get = |r| pack(at(r).read());
                    let [a, b, c, d] = [get(0), get(1), get(2), get(3)];
                    let (e, g) = pair::<false>(xor(a, get(4)), xor(c, get(6)), high);
                    let (f, h) = pair::<false>(xor(b, get(5)), xor(d, get(7)), high);
                    let (c, d) = pair::<false>(xor(a, c), xor(b, d), left);
                    let (e, f) = pair::<false>(e, f, mid);
                    let (g, h) = pair::<false>(g, h, right);
                    for (r, x) in [a, xor(a, b), c, d, e, f, g, h].into_iter().enumerate() {
                        at(r).write(unpack(x));
                    }
                }
            }
            stride / $n * $n
        }
    };
}

macro_rules! karatsuba {
    ($features:literal, $n:literal) => {
        #[target_feature(enable = $features)]
        #[inline]
        fn prepare(t: PreparedFactor) -> [V; 2] {
            [
                pack([t.value(); $n]),
                pack([F128::from_raw(t.cross.into()); $n]),
            ]
        }

        #[target_feature(enable = $features)]
        #[inline]
        fn madd<const WORD: bool>(a: V, x: V, [t, cross]: [V; 2]) -> V {
            let p = product::<0>(x, t);
            if WORD {
                let mid = product::<1>(x, t);
                let tail = product::<1>(mid, pack([F128::from_raw(0x87); $n]));
                return xor(xor(a, p), xor(up::<8>(mid), tail));
            }
            let q = product::<17>(x, t);
            let mid = xor(product::<0>(xor(x, swap::<0x4e>(x)), cross), xor(p, q));
            reduce(xor(a, p), mid, q)
        }
        #[target_feature(enable = $features)]
        #[inline]
        fn reduce(p: V, mid: V, q: V) -> V {
            let low = xor(p, up::<8>(mid));
            let high = xor(q, down::<8>(mid));
            // Fold the carry out of bit 127 before applying the same
            // 1 + x + x^2 + x^7 map to both limbs.
            let carry = xor(xor(shr::<63>(high), shr::<62>(high)), shr::<57>(high));
            let h = xor(high, down::<8>(carry));
            xor(
                xor(low, up::<8>(carry)),
                xor(xor(h, shl::<1>(h)), xor(shl::<2>(h), shl::<7>(h))),
            )
        }
        kernels!($features, $n);
    };
}

macro_rules! narrow {
    ($features:literal) => {
        use core::arch::x86_64::{
            __m256i as V, _mm256_shuffle_epi32 as swap, _mm256_slli_epi64 as shl,
            _mm256_slli_si256 as up, _mm256_srli_epi64 as shr, _mm256_srli_si256 as down,
            _mm256_xor_si256 as xor,
        };
        karatsuba!($features, 2);
    };
}

pub(super) mod paired {
    use super::{paired_product as product, *};
    narrow!("avx2,pclmulqdq");
}

pub(super) mod vp {
    use super::*;
    use core::arch::x86_64::_mm256_clmulepi64_epi128 as product;
    narrow!("avx2,vpclmulqdq");
}

pub(super) mod wide {
    use super::*;
    use core::arch::x86_64::{
        __m512i as V, _mm512_bslli_epi128 as up, _mm512_bsrli_epi128 as down,
        _mm512_clmulepi64_epi128 as product, _mm512_shuffle_epi32 as swap,
        _mm512_slli_epi64 as shl, _mm512_srli_epi64 as shr, _mm512_xor_si512 as xor,
    };
    karatsuba!("avx512f,avx512bw,vpclmulqdq", 4);

    // Accumulate the four round coefficients in parallel, reducing once per
    // group. Each 128-bit lane holds one independent Karatsuba product.
    #[target_feature(enable = "avx512f,avx512bw,vpclmulqdq")]
    #[inline]
    pub(in crate::arch::x86) fn bridge_sums(
        rows: &[[u64; 4]],
        prev: &[[u64; 4]],
        partner: &[[u64; 4]],
        weights: &[[F128; 2]],
    ) -> [F128; 4] {
        let mut p = _mm512_setzero_si512();
        let mut q = p;
        let mut cross = p;
        for (((row, prev), partner), weight) in rows.iter().zip(prev).zip(partner).zip(weights) {
            // SAFETY: each source has exactly 32 initialized bytes. No
            // alignment is required for the four unaligned loads.
            let (r, left, right, w) = unsafe {
                (
                    _mm256_loadu_si256(row.as_ptr().cast()),
                    _mm256_loadu_si256(prev.as_ptr().cast()),
                    _mm256_loadu_si256(partner.as_ptr().cast()),
                    _mm256_loadu_si256(weight.as_ptr().cast()),
                )
            };
            let r = _mm512_castsi256_si512(r);
            let lo = _mm512_shuffle_i64x2::<0x50>(r, _mm512_castsi256_si512(left));
            let hi = _mm512_shuffle_i64x2::<0x55>(r, _mm512_castsi256_si512(right));
            // [f0, f0 + f1, n, n] times [w0, w0 + w1, w0, w1].
            let x = _mm512_mask_xor_epi64(lo, 0xfc, lo, hi);
            let w = _mm512_broadcast_i64x4(w);
            let y = _mm512_mask_xor_epi64(w, 0x0c, w, _mm512_shuffle_i64x2::<0>(w, w));
            p = xor(p, product::<0>(x, y));
            q = xor(q, product::<17>(x, y));
            cross = xor(
                cross,
                product::<0>(xor(x, swap::<0x4e>(x)), xor(y, swap::<0x4e>(y))),
            );
        }
        unpack(reduce(p, xor(cross, xor(p, q)), q))
    }
}

pub(super) mod gfni {
    use super::*;
    use core::arch::x86_64::{
        __m512i as V, _mm512_clmulepi64_epi128 as product, _mm512_xor_si512 as xor,
    };

    // GFNI numbers the eight output rows from the most significant byte.
    const fn matrix(offset: usize) -> u64 {
        let mut m = 0;
        let mut i = 0;
        while i < 8 {
            let mut j = 0;
            while j < 8 {
                m |= (((0x87u64 << i) >> (j + offset)) & 1) << (8 * (7 - j) + i);
                j += 1;
            }
            i += 1;
        }
        m
    }

    #[target_feature(enable = "avx512f,avx512bw,vpclmulqdq,gfni")]
    #[inline]
    fn prepare(t: PreparedFactor) -> [V; 2] {
        let scalar = pack([t.value(); 4]);
        let shifted = pack([F128::from_raw(t.shifted); 4]);
        [
            _mm512_unpacklo_epi64(scalar, shifted),
            _mm512_unpackhi_epi64(scalar, shifted),
        ]
    }

    #[target_feature(enable = "avx512f,avx512bw,vpclmulqdq,gfni")]
    #[inline]
    fn madd<const WORD: bool>(a: V, x: V, [lo, hi]: [V; 2]) -> V {
        let p = product::<0>(x, lo);
        let (low, mid) = if WORD {
            (xor(a, p), product::<1>(x, lo))
        } else {
            (
                _mm512_ternarylogic_epi64::<0x96>(a, p, product::<17>(x, lo)),
                xor(product::<0>(x, hi), product::<17>(x, hi)),
            )
        };
        // Each byte of the remaining high limb contributes to two adjacent bytes.
        const MAP: u128 = matrix(0) as u128 | ((matrix(8) as u128) << 64);
        let bytes = _mm512_gf2p8affine_epi64_epi8::<0>(
            _mm512_shuffle_epi32::<0xee>(mid),
            pack([F128::from_raw(MAP); 4]),
        );
        let aligned = _mm512_unpacklo_epi64(bytes, mid);
        let carry = _mm512_unpackhi_epi64(
            _mm512_slli_epi64::<8>(bytes),
            _mm512_srli_epi64::<56>(bytes),
        );
        _mm512_ternarylogic_epi64::<0x96>(low, aligned, carry)
    }
    kernels!("avx512f,avx512bw,vpclmulqdq,gfni", 4);
}
