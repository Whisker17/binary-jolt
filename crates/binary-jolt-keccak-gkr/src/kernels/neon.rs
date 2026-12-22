// Adapted from leanEthereum/leanVM at 5bd58de3; includes 8216589d, dd51f0f5.
// SPDX-License-Identifier: MIT OR Apache-2.0
use super::skip_words::SkipAcc;
use core::arch::aarch64::{
    uint32x4_t, uint64x2_t, uint8x16_t, vandq_u8, vdupq_n_u64, vdupq_n_u8, veorq_u32, veorq_u64,
    veorq_u8, vextq_u32, vget_high_u32, vget_low_u32, vld1_u32, vld1q_u32, vld1q_u64, vld1q_u8,
    vld2q_u8, vmovl_u32, vqtbl1q_u8, vreinterpretq_u16_u8, vreinterpretq_u32_u16,
    vreinterpretq_u32_u64, vreinterpretq_u32_u8, vreinterpretq_u64_u32, vreinterpretq_u8_u32,
    vshrq_n_u8, vst1_u32, vst1q_u32, vst1q_u64, vzip1q_u16, vzip1q_u32, vzip1q_u64, vzip1q_u8,
    vzip2q_u16, vzip2q_u8,
};
use core::mem::transmute;

use super::{
    BLOCK_WORDS, FIELD_WORDS, GROUP, LAST_AT, LOW_AT, MIXED, MIXED_PADDED, NIBBLES, PACKS, RMFE,
    SUMS_AT, VECTOR_LANES, VECTOR_OUTPUTS,
};

/// A linear map is the sum of its nibbles' images, so each byte of sixteen embeddings is four
/// table lookups.
#[inline(always)]
pub fn embed(words: &[u64; BLOCK_WORDS]) -> [u32; PACKS] {
    // SAFETY: NEON/PMULL are enabled at compile time; table loads read 16 bytes, each
    // interleaved load reads 32 of the 64 input bytes, and stores stay within PACKS
    // outputs.
    unsafe {
        let t: [uint8x16_t; 12] = std::array::from_fn(|i| vld1q_u8(NIBBLES[i].as_ptr()));
        let mask = vdupq_n_u8(0x0f);
        let mut out = [0u32; PACKS];
        for half in 0..2 {
            // Pack `q` is bytes `2q` and `2q + 1`: the low bytes and the high bytes of sixteen.
            let bytes = vld2q_u8(words.as_ptr().cast::<u8>().add(32 * half));
            let nibbles = [
                vandq_u8(bytes.0, mask),
                vshrq_n_u8(bytes.0, 4),
                vandq_u8(bytes.1, mask),
                vshrq_n_u8(bytes.1, 4),
            ];
            let byte = |k: usize| {
                let look = |n: usize| vqtbl1q_u8(t[4 * k + n], nibbles[n]);
                veorq_u8(veorq_u8(look(0), look(1)), veorq_u8(look(2), look(3)))
            };
            let (b0, b1, b2) = (byte(0), byte(1), byte(2));
            let zero = vdupq_n_u8(0);
            let (lo, hi) = (vzip1q_u8(b0, b1), vzip2q_u8(b0, b1));
            let (top_lo, top_hi) = (vzip1q_u8(b2, zero), vzip2q_u8(b2, zero));
            let dst = out.as_mut_ptr().add(16 * half);
            for (i, (l, h)) in [(lo, top_lo), (hi, top_hi)].into_iter().enumerate() {
                let (l, h) = (vreinterpretq_u16_u8(l), vreinterpretq_u16_u8(h));
                vst1q_u32(dst.add(8 * i), vreinterpretq_u32_u16(vzip1q_u16(l, h)));
                vst1q_u32(dst.add(8 * i + 4), vreinterpretq_u32_u16(vzip2q_u16(l, h)));
            }
        }
        out
    }
}

/// Two packs, a lane each.
#[inline(always)]
unsafe fn load(p: *const u32) -> uint64x2_t {
    // SAFETY: the caller provides two readable u32s at p; NEON is available and the load
    // permits unaligned addresses.
    unsafe { vmovl_u32(vld1_u32(p)) }
}

/// The low and high extensions commute. Shuffle only the four input vectors,
/// then form the other five vectors of low mixed points by addition.
#[inline(always)]
fn extend_vectors(v: [uint32x4_t; 4], out: &mut [u32; VECTOR_OUTPUTS]) -> uint32x4_t {
    const FIRST: [u8; 16] = [0, 1, 2, 3, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7];
    const SECOND: [u8; 16] = [4, 5, 6, 7, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15];
    // SAFETY: NEON is enabled; both lookup tables hold 16 bytes. Stores cover
    // slots 0..SUMS_AT and SUMS_AT..VECTOR_OUTPUTS of the exclusive output array.
    unsafe {
        let out = out.as_mut_ptr();
        let (first, second) = (vld1q_u8(FIRST.as_ptr()), vld1q_u8(SECOND.as_ptr()));
        let high = |[a, b, c, d]: [uint32x4_t; 4]| {
            let (ab, cd) = (veorq_u32(a, b), veorq_u32(c, d));
            [ab, cd, veorq_u32(a, c), veorq_u32(b, d), veorq_u32(ab, cd)]
        };
        let mixed = |w| {
            let b = vreinterpretq_u8_u32(w);
            vreinterpretq_u32_u8(veorq_u8(vqtbl1q_u8(b, first), vqtbl1q_u8(b, second)))
        };
        let low = v.map(mixed);
        for (k, w) in high(v).into_iter().enumerate() {
            vst1q_u32(out.add(VECTOR_LANES * k), w);
        }
        for (k, w) in low.into_iter().enumerate() {
            vst1q_u32(out.add(LOW_AT + VECTOR_LANES * k), w);
        }
        for (k, w) in high(low).into_iter().enumerate() {
            vst1q_u32(out.add(LOW_AT + VECTOR_LANES * (k + low.len())), w);
        }
        // Lanes 0 and 1 of a vector's low mixed points add to its lane sum: two vectors at a time.
        let pair = |a: uint32x4_t, b: uint32x4_t| {
            let z = vzip1q_u32(a, b);
            veorq_u32(z, vextq_u32::<2>(z, z))
        };
        let sums = vreinterpretq_u32_u64(vzip1q_u64(
            vreinterpretq_u64_u32(pair(low[0], low[1])),
            vreinterpretq_u64_u32(pair(low[2], low[3])),
        ));
        let mixed_sums = mixed(sums);
        vst1q_u32(out.add(SUMS_AT), sums);
        vst1q_u32(out.add(SUMS_AT + VECTOR_LANES), mixed_sums);
        mixed_sums
    }
}

#[inline(always)]
pub fn embed_extend(words: &[u64; BLOCK_WORDS], out: &mut [u32; MIXED_PADDED]) {
    // SAFETY: NEON is enabled; the eight four-word loads cover exactly PACKS
    // embeddings. The final two-word store covers LAST_AT..LAST_AT + 2 within MIXED_PADDED.
    unsafe {
        let e = embed(words);
        let v = |half: usize| -> [uint32x4_t; 4] {
            std::array::from_fn(|k| vld1q_u32(e.as_ptr().add(16 * half + 4 * k)))
        };
        let last0 = extend_vectors(v(0), (&mut out[..VECTOR_OUTPUTS]).try_into().unwrap());
        let last1 = extend_vectors(
            v(1),
            (&mut out[VECTOR_OUTPUTS..LAST_AT]).try_into().unwrap(),
        );
        let z = vzip1q_u32(last0, last1);
        vst1_u32(
            out.as_mut_ptr().add(LAST_AT),
            vget_low_u32(veorq_u32(z, vextq_u32::<2>(z, z))),
        );
    }
}

/// The product of the low lanes, and of the high lanes, written out: the intrinsics take the
/// lanes as scalars, so the compiler splits loads in general registers and moves each
/// operand over on its own.
#[inline(always)]
pub(crate) fn mul_lo(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
    let out;
    // SAFETY: PMULL is enabled at compile time; the assembly uses only its value operands
    // and declared vector output, with no memory or stack access.
    unsafe {
        core::arch::asm!(
            "pmull {o:v}.1q, {a:v}.1d, {b:v}.1d",
            o = lateout(vreg) out, a = in(vreg) a, b = in(vreg) b,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    out
}

#[inline(always)]
pub(crate) fn mul_hi(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
    let out;
    // SAFETY: PMULL is enabled at compile time; the assembly uses only its value operands
    // and declared vector output, with no memory or stack access.
    unsafe {
        core::arch::asm!(
            "pmull2 {o:v}.1q, {a:v}.2d, {b:v}.2d",
            o = lateout(vreg) out, a = in(vreg) a, b = in(vreg) b,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    out
}

#[inline(always)]
pub fn products<const N: usize>(a: &[u32; N], b: &[u32; N], c: &[u32; N]) -> [u64; N] {
    const { assert!(N.is_multiple_of(2)) }
    // SAFETY: PMULL is enabled and each load covers one of the N/2 pairs.
    unsafe {
        let ones = vdupq_n_u64(u64::from(RMFE.ones));
        let mut out = [0u64; N];
        for (i, pair) in out.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let (za, zb, zc) = (
                load(a.as_ptr().add(2 * i)),
                load(b.as_ptr().add(2 * i)),
                load(c.as_ptr().add(2 * i)),
            );
            let linear = veorq_u64(za, zc);
            let even = veorq_u64(mul_lo(zb, zc), mul_lo(linear, ones));
            let odd = veorq_u64(mul_hi(zb, zc), mul_hi(linear, ones));
            vst1q_u64(pair.as_mut_ptr(), vzip1q_u64(even, odd));
        }
        out
    }
}

/// Each product has at most 47 bits, even the one from the high lanes.
/// Use its low lane directly for both weight limbs to avoid repacking.
/// Padding slots past `2 * MIXED` are skipped because [`extend`] leaves them zero.
#[inline(always)]
pub(super) fn skip_row(
    acc: &mut SkipAcc,
    e: &[[u32; MIXED_PADDED]; 5],
    weights: [&[u64; FIELD_WORDS]; 5],
) {
    // SAFETY: NEON/PMULL are enabled at compile time; two-slot loads stay within MIXED_PADDED,
    // and contiguous accumulator pointers stay within `acc.0[k][..2 * MIXED]`.
    unsafe {
        let w: [[uint64x2_t; FIELD_WORDS]; 5] =
            std::array::from_fn(|x| std::array::from_fn(|k| vdupq_n_u64(weights[x][k])));
        let acc0 = acc.0[0].as_mut_ptr().cast::<u64>();
        let acc1 = acc.0[1].as_mut_ptr().cast::<u64>();
        for p in (0..2 * MIXED).step_by(2) {
            let z: [uint64x2_t; 5] = std::array::from_fn(|x| load(e[x].as_ptr().add(p)));
            let dst0 = acc0.add(2 * p);
            let dst1 = acc1.add(2 * p);
            let mut sums = [
                [vld1q_u64(dst0), vld1q_u64(dst0.add(2))],
                [vld1q_u64(dst1), vld1q_u64(dst1.add(2))],
            ];
            for x in 0..5 {
                let (zb, zc) = (z[(x + 1) % 5], z[(x + 2) % 5]);
                let (even, odd) = (mul_lo(zb, zc), mul_hi(zb, zc));
                for k in 0..FIELD_WORDS {
                    sums[k][0] = veorq_u64(sums[k][0], mul_lo(even, w[x][k]));
                    sums[k][1] = veorq_u64(sums[k][1], mul_lo(odd, w[x][k]));
                }
            }
            vst1q_u64(dst0, sums[0][0]);
            vst1q_u64(dst0.add(2), sums[0][1]);
            vst1q_u64(dst1, sums[1][0]);
            vst1q_u64(dst1.add(2), sums[1][1]);
        }
    }
}

#[inline(always)]
pub fn fold_group(e: &[u32; GROUP], weights: &[[u64; GROUP]; FIELD_WORDS]) -> [u128; FIELD_WORDS] {
    const { assert!(GROUP.is_multiple_of(4)) }
    // SAFETY: Each four-pack load and both pairs of weight loads stay in GROUP.
    // NEON and PMULL are enabled, and u128 accepts every 128-bit vector pattern.
    unsafe {
        let mut sums = [[vdupq_n_u64(0); FIELD_WORDS]; 2];
        for q in (0..GROUP).step_by(4) {
            let packs = vld1q_u32(e.as_ptr().add(q));
            let pairs = [
                vmovl_u32(vget_low_u32(packs)),
                vmovl_u32(vget_high_u32(packs)),
            ];
            for (i, pair) in pairs.into_iter().enumerate() {
                for (sum, weight) in sums[i].iter_mut().zip(weights) {
                    let w = vld1q_u64(weight.as_ptr().add(q + 2 * i));
                    *sum = veorq_u64(*sum, veorq_u64(mul_lo(pair, w), mul_hi(pair, w)));
                }
            }
        }
        std::array::from_fn(|k| transmute::<uint64x2_t, u128>(veorq_u64(sums[0][k], sums[1][k])))
    }
}
