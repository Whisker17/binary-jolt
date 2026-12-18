//! Hybrid NEON SHA3 and scalar Keccak-f[1600]
//! leaf and Merkle-node hashing for little-endian AArch64 with ARMv8.2-SHA3.

use crate::parallel::SliceWriter;
use binary_jolt_verifier::whir::merkle::{hash_leaf_in, Digest};
use core::arch::aarch64::{
    uint64x2_t, vbcaxq_u64, vcombine_u64, vdupq_n_u64, veor3q_u64, veorq_u64, vld1_u64, vld1q_u64,
    vld1q_u8, vrax1q_u64, vreinterpretq_u64_u8, vreinterpretq_u8_u64, vst1q_u8, vtrn1q_u64,
    vtrn2q_u64, vxarq_u64,
};
use core::mem::transmute;
use jolt_field::{CanonicalBytes, F128};

const RHO_R: [i32; 25] = [
    0, 63, 2, 36, 37, 28, 20, 58, 9, 44, 61, 54, 21, 39, 25, 23, 19, 49, 43, 56, 46, 62, 3, 8, 50,
];

const RHO_L: [u32; 25] = [
    0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14,
];

const RC_U64: [u64; 24] = [
    0x0000_0000_0000_0001,
    0x0000_0000_0000_8082,
    0x8000_0000_0000_808a,
    0x8000_0000_8000_8000,
    0x0000_0000_0000_808b,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8009,
    0x0000_0000_0000_008a,
    0x0000_0000_0000_0088,
    0x0000_0000_8000_8009,
    0x0000_0000_8000_000a,
    0x0000_0000_8000_808b,
    0x8000_0000_0000_008b,
    0x8000_0000_0000_8089,
    0x8000_0000_0000_8003,
    0x8000_0000_0000_8002,
    0x8000_0000_0000_0080,
    0x0000_0000_0000_800a,
    0x8000_0000_8000_000a,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8080,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8008,
];

// SAFETY: `[u64; 2]` and `uint64x2_t` have identical 16-byte layout on little-endian aarch64.
const RC_V: [uint64x2_t; 24] = unsafe {
    transmute([
        [RC_U64[0]; 2],
        [RC_U64[1]; 2],
        [RC_U64[2]; 2],
        [RC_U64[3]; 2],
        [RC_U64[4]; 2],
        [RC_U64[5]; 2],
        [RC_U64[6]; 2],
        [RC_U64[7]; 2],
        [RC_U64[8]; 2],
        [RC_U64[9]; 2],
        [RC_U64[10]; 2],
        [RC_U64[11]; 2],
        [RC_U64[12]; 2],
        [RC_U64[13]; 2],
        [RC_U64[14]; 2],
        [RC_U64[15]; 2],
        [RC_U64[16]; 2],
        [RC_U64[17]; 2],
        [RC_U64[18]; 2],
        [RC_U64[19]; 2],
        [RC_U64[20]; 2],
        [RC_U64[21]; 2],
        [RC_U64[22]; 2],
        [RC_U64[23]; 2],
    ])
};

#[inline(always)]
pub(super) fn sha3_available() -> bool {
    #[cfg(target_feature = "sha3")]
    {
        true
    }
    #[cfg(not(target_feature = "sha3"))]
    {
        std::arch::is_aarch64_feature_detected!("sha3")
    }
}

#[target_feature(enable = "sha3")]
#[inline]
unsafe fn round_v(s: &mut [uint64x2_t; 25], rc: uint64x2_t) {
    let p0 = veor3q_u64(veor3q_u64(s[0], s[5], s[10]), s[15], s[20]);
    let p1 = veor3q_u64(veor3q_u64(s[1], s[6], s[11]), s[16], s[21]);
    let p2 = veor3q_u64(veor3q_u64(s[2], s[7], s[12]), s[17], s[22]);
    let p3 = veor3q_u64(veor3q_u64(s[3], s[8], s[13]), s[18], s[23]);
    let p4 = veor3q_u64(veor3q_u64(s[4], s[9], s[14]), s[19], s[24]);

    let d0 = vrax1q_u64(p4, p1);
    let d1 = vrax1q_u64(p0, p2);
    let d2 = vrax1q_u64(p1, p3);
    let d3 = vrax1q_u64(p2, p4);
    let d4 = vrax1q_u64(p3, p0);

    let b0 = veorq_u64(s[0], d0);
    let b1 = vxarq_u64::<{ RHO_R[6] }>(s[6], d1);
    let b2 = vxarq_u64::<{ RHO_R[12] }>(s[12], d2);
    let b3 = vxarq_u64::<{ RHO_R[18] }>(s[18], d3);
    let b4 = vxarq_u64::<{ RHO_R[24] }>(s[24], d4);

    let b5 = vxarq_u64::<{ RHO_R[3] }>(s[3], d3);
    let b6 = vxarq_u64::<{ RHO_R[9] }>(s[9], d4);
    let b7 = vxarq_u64::<{ RHO_R[10] }>(s[10], d0);
    let b8 = vxarq_u64::<{ RHO_R[16] }>(s[16], d1);
    let b9 = vxarq_u64::<{ RHO_R[22] }>(s[22], d2);

    let b10 = vxarq_u64::<{ RHO_R[1] }>(s[1], d1);
    let b11 = vxarq_u64::<{ RHO_R[7] }>(s[7], d2);
    let b12 = vxarq_u64::<{ RHO_R[13] }>(s[13], d3);
    let b13 = vxarq_u64::<{ RHO_R[19] }>(s[19], d4);
    let b14 = vxarq_u64::<{ RHO_R[20] }>(s[20], d0);

    let b15 = vxarq_u64::<{ RHO_R[4] }>(s[4], d4);
    let b16 = vxarq_u64::<{ RHO_R[5] }>(s[5], d0);
    let b17 = vxarq_u64::<{ RHO_R[11] }>(s[11], d1);
    let b18 = vxarq_u64::<{ RHO_R[17] }>(s[17], d2);
    let b19 = vxarq_u64::<{ RHO_R[23] }>(s[23], d3);

    let b20 = vxarq_u64::<{ RHO_R[2] }>(s[2], d2);
    let b21 = vxarq_u64::<{ RHO_R[8] }>(s[8], d3);
    let b22 = vxarq_u64::<{ RHO_R[14] }>(s[14], d4);
    let b23 = vxarq_u64::<{ RHO_R[15] }>(s[15], d0);
    let b24 = vxarq_u64::<{ RHO_R[21] }>(s[21], d1);

    s[0] = veorq_u64(vbcaxq_u64(b0, b2, b1), rc);
    s[1] = vbcaxq_u64(b1, b3, b2);
    s[2] = vbcaxq_u64(b2, b4, b3);
    s[3] = vbcaxq_u64(b3, b0, b4);
    s[4] = vbcaxq_u64(b4, b1, b0);

    s[5] = vbcaxq_u64(b5, b7, b6);
    s[6] = vbcaxq_u64(b6, b8, b7);
    s[7] = vbcaxq_u64(b7, b9, b8);
    s[8] = vbcaxq_u64(b8, b5, b9);
    s[9] = vbcaxq_u64(b9, b6, b5);

    s[10] = vbcaxq_u64(b10, b12, b11);
    s[11] = vbcaxq_u64(b11, b13, b12);
    s[12] = vbcaxq_u64(b12, b14, b13);
    s[13] = vbcaxq_u64(b13, b10, b14);
    s[14] = vbcaxq_u64(b14, b11, b10);

    s[15] = vbcaxq_u64(b15, b17, b16);
    s[16] = vbcaxq_u64(b16, b18, b17);
    s[17] = vbcaxq_u64(b17, b19, b18);
    s[18] = vbcaxq_u64(b18, b15, b19);
    s[19] = vbcaxq_u64(b19, b16, b15);

    s[20] = vbcaxq_u64(b20, b22, b21);
    s[21] = vbcaxq_u64(b21, b23, b22);
    s[22] = vbcaxq_u64(b22, b24, b23);
    s[23] = vbcaxq_u64(b23, b20, b24);
    s[24] = vbcaxq_u64(b24, b21, b20);
}

#[inline(always)]
fn round_s(s: &mut [u64; 25], rc: u64) {
    let p0 = s[0] ^ s[5] ^ s[10] ^ s[15] ^ s[20];
    let p1 = s[1] ^ s[6] ^ s[11] ^ s[16] ^ s[21];
    let p2 = s[2] ^ s[7] ^ s[12] ^ s[17] ^ s[22];
    let p3 = s[3] ^ s[8] ^ s[13] ^ s[18] ^ s[23];
    let p4 = s[4] ^ s[9] ^ s[14] ^ s[19] ^ s[24];

    let d0 = p4 ^ p1.rotate_left(1);
    let d1 = p0 ^ p2.rotate_left(1);
    let d2 = p1 ^ p3.rotate_left(1);
    let d3 = p2 ^ p4.rotate_left(1);
    let d4 = p3 ^ p0.rotate_left(1);

    let b0 = s[0] ^ d0;
    let b1 = (s[6] ^ d1).rotate_left(RHO_L[6]);
    let b2 = (s[12] ^ d2).rotate_left(RHO_L[12]);
    let b3 = (s[18] ^ d3).rotate_left(RHO_L[18]);
    let b4 = (s[24] ^ d4).rotate_left(RHO_L[24]);

    let b5 = (s[3] ^ d3).rotate_left(RHO_L[3]);
    let b6 = (s[9] ^ d4).rotate_left(RHO_L[9]);
    let b7 = (s[10] ^ d0).rotate_left(RHO_L[10]);
    let b8 = (s[16] ^ d1).rotate_left(RHO_L[16]);
    let b9 = (s[22] ^ d2).rotate_left(RHO_L[22]);

    let b10 = (s[1] ^ d1).rotate_left(RHO_L[1]);
    let b11 = (s[7] ^ d2).rotate_left(RHO_L[7]);
    let b12 = (s[13] ^ d3).rotate_left(RHO_L[13]);
    let b13 = (s[19] ^ d4).rotate_left(RHO_L[19]);
    let b14 = (s[20] ^ d0).rotate_left(RHO_L[20]);

    let b15 = (s[4] ^ d4).rotate_left(RHO_L[4]);
    let b16 = (s[5] ^ d0).rotate_left(RHO_L[5]);
    let b17 = (s[11] ^ d1).rotate_left(RHO_L[11]);
    let b18 = (s[17] ^ d2).rotate_left(RHO_L[17]);
    let b19 = (s[23] ^ d3).rotate_left(RHO_L[23]);

    let b20 = (s[2] ^ d2).rotate_left(RHO_L[2]);
    let b21 = (s[8] ^ d3).rotate_left(RHO_L[8]);
    let b22 = (s[14] ^ d4).rotate_left(RHO_L[14]);
    let b23 = (s[15] ^ d0).rotate_left(RHO_L[15]);
    let b24 = (s[21] ^ d1).rotate_left(RHO_L[21]);

    s[0] = (b0 ^ ((!b1) & b2)) ^ rc;
    s[1] = b1 ^ ((!b2) & b3);
    s[2] = b2 ^ ((!b3) & b4);
    s[3] = b3 ^ ((!b4) & b0);
    s[4] = b4 ^ ((!b0) & b1);

    s[5] = b5 ^ ((!b6) & b7);
    s[6] = b6 ^ ((!b7) & b8);
    s[7] = b7 ^ ((!b8) & b9);
    s[8] = b8 ^ ((!b9) & b5);
    s[9] = b9 ^ ((!b5) & b6);

    s[10] = b10 ^ ((!b11) & b12);
    s[11] = b11 ^ ((!b12) & b13);
    s[12] = b12 ^ ((!b13) & b14);
    s[13] = b13 ^ ((!b14) & b10);
    s[14] = b14 ^ ((!b10) & b11);

    s[15] = b15 ^ ((!b16) & b17);
    s[16] = b16 ^ ((!b17) & b18);
    s[17] = b17 ^ ((!b18) & b19);
    s[18] = b18 ^ ((!b19) & b15);
    s[19] = b19 ^ ((!b15) & b16);

    s[20] = b20 ^ ((!b21) & b22);
    s[21] = b21 ^ ((!b22) & b23);
    s[22] = b22 ^ ((!b23) & b24);
    s[23] = b23 ^ ((!b24) & b20);
    s[24] = b24 ^ ((!b20) & b21);
}

// Keep one pair in NEON registers while the scalar state advances 12 rounds
// on the integer units. The second pair completes the scalar permutation.
#[target_feature(enable = "sha3")]
#[inline]
unsafe fn permute_5w(a: &mut [uint64x2_t; 25], b: &mut [uint64x2_t; 25], s: &mut [u64; 25]) {
    #[cfg(feature = "test-utils")]
    binary_jolt_verifier::whir::work::permutations(5);
    for r in 0..12 {
        round_v(a, RC_V[2 * r]);
        round_v(a, RC_V[2 * r + 1]);
        round_s(s, RC_U64[r]);
    }
    for r in 0..12 {
        round_v(b, RC_V[2 * r]);
        round_v(b, RC_V[2 * r + 1]);
        round_s(s, RC_U64[r + 12]);
    }
}

#[inline(always)]
unsafe fn squeeze_5w(a: &[uint64x2_t; 25], b: &[uint64x2_t; 25], s: &[u64; 25]) -> [Digest; 5] {
    let [d0, d1] = squeeze_v2(a);
    let [d2, d3] = squeeze_v2(b);
    [d0, d1, d2, d3, squeeze_s1(s)]
}

#[target_feature(enable = "sha3")]
#[inline]
unsafe fn permute_3w(v: &mut [uint64x2_t; 25], s: &mut [u64; 25]) {
    #[cfg(feature = "test-utils")]
    binary_jolt_verifier::whir::work::permutations(3);
    for r in 0..24 {
        round_v(v, RC_V[r]);
        round_s(s, RC_U64[r]);
    }
}

#[target_feature(enable = "sha3")]
#[inline]
unsafe fn permute_2w(v: &mut [uint64x2_t; 25]) {
    #[cfg(feature = "test-utils")]
    binary_jolt_verifier::whir::work::permutations(2);
    for &rc in &RC_V {
        round_v(v, rc);
    }
}

// Leave four messages for two NEON pairs instead of hashing the last
// message separately after a final triple.
fn triple_prefix(total: usize) -> usize {
    if total % 3 == 1 {
        total.saturating_sub(4)
    } else {
        total - total % 3
    }
}

#[inline(always)]
unsafe fn squeeze_v2(v: &[uint64x2_t; 25]) -> [Digest; 2] {
    let mut out = [[0u8; 32]; 2];
    vst1q_u8(
        out[0].as_mut_ptr(),
        vreinterpretq_u8_u64(vtrn1q_u64(v[0], v[1])),
    );
    vst1q_u8(
        out[1].as_mut_ptr(),
        vreinterpretq_u8_u64(vtrn2q_u64(v[0], v[1])),
    );
    vst1q_u8(
        out[0].as_mut_ptr().add(16),
        vreinterpretq_u8_u64(vtrn1q_u64(v[2], v[3])),
    );
    vst1q_u8(
        out[1].as_mut_ptr().add(16),
        vreinterpretq_u8_u64(vtrn2q_u64(v[2], v[3])),
    );
    out
}

#[inline(always)]
fn squeeze_s1(s: &[u64; 25]) -> Digest {
    let mut out = [0u8; 32];
    out[0..8].copy_from_slice(&s[0].to_le_bytes());
    out[8..16].copy_from_slice(&s[1].to_le_bytes());
    out[16..24].copy_from_slice(&s[2].to_le_bytes());
    out[24..32].copy_from_slice(&s[3].to_le_bytes());
    out
}

#[inline(always)]
unsafe fn absorb_u64_block_v<const FIRST: bool>(
    v: &mut [uint64x2_t; 25],
    p0: *const u64,
    p1: *const u64,
    words: usize,
) {
    let pairs = words / 2;
    for pair in 0..pairs {
        let off = pair * 2;
        let a = vld1q_u64(p0.add(off));
        let b = vld1q_u64(p1.add(off));
        let t0 = vtrn1q_u64(a, b);
        let t1 = vtrn2q_u64(a, b);
        if FIRST {
            v[off] = t0;
            v[off + 1] = t1;
        } else {
            v[off] = veorq_u64(v[off], t0);
            v[off + 1] = veorq_u64(v[off + 1], t1);
        }
    }
    if words & 1 != 0 {
        let last = 2 * pairs;
        let pair = vcombine_u64(vld1_u64(p0.add(last)), vld1_u64(p1.add(last)));
        if FIRST {
            v[last] = pair;
        } else {
            v[last] = veorq_u64(v[last], pair);
        }
    }
}

#[inline(always)]
unsafe fn absorb_u64_block_s<const FIRST: bool>(s: &mut [u64; 25], p2: *const u64, words: usize) {
    for (word, slot) in s.iter_mut().enumerate().take(words) {
        let val = *p2.add(word);
        if FIRST {
            *slot = val;
        } else {
            *slot ^= val;
        }
    }
}

#[inline(always)]
unsafe fn absorb_bytes_block_v<const FIRST: bool>(
    v: &mut [uint64x2_t; 25],
    p0: *const u8,
    p1: *const u8,
    words: usize,
) {
    let pairs = words / 2;
    for pair in 0..pairs {
        let off = pair * 16;
        let a = vreinterpretq_u64_u8(vld1q_u8(p0.add(off)));
        let b = vreinterpretq_u64_u8(vld1q_u8(p1.add(off)));
        let t0 = vtrn1q_u64(a, b);
        let t1 = vtrn2q_u64(a, b);
        if FIRST {
            v[2 * pair] = t0;
            v[2 * pair + 1] = t1;
        } else {
            v[2 * pair] = veorq_u64(v[2 * pair], t0);
            v[2 * pair + 1] = veorq_u64(v[2 * pair + 1], t1);
        }
    }
    if words & 1 != 0 {
        let last = 2 * pairs;
        let w0 = p0.add(last * 8).cast::<u64>().read_unaligned();
        let w1 = p1.add(last * 8).cast::<u64>().read_unaligned();
        let pair: uint64x2_t = transmute([w0, w1]);
        if FIRST {
            v[last] = pair;
        } else {
            v[last] = veorq_u64(v[last], pair);
        }
    }
}

#[inline(always)]
unsafe fn absorb_bytes_block_s<const FIRST: bool>(s: &mut [u64; 25], p2: *const u8, words: usize) {
    for (word, slot) in s.iter_mut().enumerate().take(words) {
        let val = p2.add(word * 8).cast::<u64>().read_unaligned();
        if FIRST {
            *slot = val;
        } else {
            *slot ^= val;
        }
    }
}

#[inline(always)]
unsafe fn absorb_u64_block_v_const<const FIRST: bool, const WORDS: usize>(
    v: &mut [uint64x2_t; 25],
    p0: *const u64,
    p1: *const u64,
) {
    let mut pair = 0usize;
    while pair < WORDS / 2 {
        let off = pair * 2;
        let a = vld1q_u64(p0.add(off));
        let b = vld1q_u64(p1.add(off));
        let t0 = vtrn1q_u64(a, b);
        let t1 = vtrn2q_u64(a, b);
        if FIRST {
            v[off] = t0;
            v[off + 1] = t1;
        } else {
            v[off] = veorq_u64(v[off], t0);
            v[off + 1] = veorq_u64(v[off + 1], t1);
        }
        pair += 1;
    }
    if WORDS & 1 != 0 {
        let last = WORDS - 1;
        let pair = vcombine_u64(vld1_u64(p0.add(last)), vld1_u64(p1.add(last)));
        if FIRST {
            v[last] = pair;
        } else {
            v[last] = veorq_u64(v[last], pair);
        }
    }
}

#[inline(always)]
unsafe fn absorb_u64_block_s_const<const FIRST: bool, const WORDS: usize>(
    s: &mut [u64; 25],
    p2: *const u64,
) {
    let mut word = 0usize;
    while word < WORDS {
        let val = *p2.add(word);
        if FIRST {
            s[word] = val;
        } else {
            s[word] ^= val;
        }
        word += 1;
    }
}

#[inline(never)]
#[target_feature(enable = "sha3")]
unsafe fn hash_f128_hybrid_const<const DOMAIN: u8, const ENTRIES: usize>(
    data: &[F128],
    out: &mut SliceWriter<'_, Digest>,
) {
    const RATE_WORDS: usize = 17;
    let total = out.len();
    let total_words = ENTRIES * 2;
    let len = ENTRIES * 16;
    let full_blocks = total_words / RATE_WORDS;
    let base_u64 = data.as_ptr().cast::<u64>();
    let zero_v = vdupq_n_u64(0);
    let dom_v = vdupq_n_u64(u64::from(DOMAIN));
    let top_v = vdupq_n_u64(1u64 << 63);

    let mut index = 0usize;
    while total - index >= 5 && !matches!(total - index, 6 | 8) {
        #[cfg(feature = "test-utils")]
        binary_jolt_verifier::whir::work::simd_hashes(len, 5);
        let p0 = base_u64.add(index * total_words);
        let p1 = p0.add(total_words);
        let p2 = p1.add(total_words);
        let p3 = p2.add(total_words);
        let p4 = p3.add(total_words);
        let mut a = [zero_v; 25];
        let mut b = [zero_v; 25];
        let mut s = [0u64; 25];

        for block in 0..full_blocks {
            let off = block * RATE_WORDS;
            absorb_u64_block_v_const::<false, RATE_WORDS>(&mut a, p0.add(off), p1.add(off));
            absorb_u64_block_v_const::<false, RATE_WORDS>(&mut b, p2.add(off), p3.add(off));
            absorb_u64_block_s_const::<false, RATE_WORDS>(&mut s, p4.add(off));
            permute_5w(&mut a, &mut b, &mut s);
        }
        let off = full_blocks * RATE_WORDS;
        let rem = total_words % RATE_WORDS;
        absorb_u64_block_v::<false>(&mut a, p0.add(off), p1.add(off), rem);
        absorb_u64_block_v::<false>(&mut b, p2.add(off), p3.add(off), rem);
        absorb_u64_block_s::<false>(&mut s, p4.add(off), rem);
        for v in [&mut a, &mut b] {
            v[rem] = veorq_u64(v[rem], dom_v);
            v[16] = veorq_u64(v[16], top_v);
        }
        s[rem] ^= u64::from(DOMAIN);
        s[16] ^= 1u64 << 63;
        permute_5w(&mut a, &mut b, &mut s);
        out.write_chunk(squeeze_5w(&a, &b, &s));
        index += 5;
    }

    while index + 2 <= total {
        #[cfg(feature = "test-utils")]
        binary_jolt_verifier::whir::work::simd_hashes(len, 2);
        let p0 = base_u64.add(index * total_words);
        let p1 = base_u64.add((index + 1) * total_words);
        let rem_words = total_words % RATE_WORDS;
        let mut v = [zero_v; 25];
        for block in 0..full_blocks {
            let off = block * RATE_WORDS;
            if block == 0 {
                absorb_u64_block_v_const::<true, RATE_WORDS>(&mut v, p0, p1);
            } else {
                absorb_u64_block_v_const::<false, RATE_WORDS>(&mut v, p0.add(off), p1.add(off));
            }
            permute_2w(&mut v);
        }
        let tail_off = full_blocks * RATE_WORDS;
        if rem_words > 0 {
            if full_blocks == 0 {
                absorb_u64_block_v::<true>(&mut v, p0, p1, rem_words);
            } else {
                absorb_u64_block_v::<false>(&mut v, p0.add(tail_off), p1.add(tail_off), rem_words);
            }
        }
        v[rem_words] = veorq_u64(v[rem_words], dom_v);
        v[16] = veorq_u64(v[16], top_v);
        permute_2w(&mut v);
        out.write_chunk(squeeze_v2(&v));
        index += 2;
    }

    if index < total {
        let mut buf = [0u8; 512];
        let leaf = &data[index * ENTRIES..(index + 1) * ENTRIES];
        for (value, dst) in leaf.iter().zip(buf[..len].as_chunks_mut::<16>().0) {
            value.to_bytes_le(dst);
        }
        out.write_one(hash_leaf_in::<DOMAIN>(&buf[..len]));
    }
}

/// Hashes `out.len()` `F128` leaves of `entries_per_leaf` elements each using
/// hybrid NEON SHA3 and scalar Keccak-f[1600].
///
/// # Safety
/// Caller must guarantee `sha3` feature support and `data.len() == out.len() * entries_per_leaf`.
#[target_feature(enable = "sha3")]
pub(super) unsafe fn hash_f128_hybrid<const DOMAIN: u8>(
    data: &[F128],
    entries_per_leaf: usize,
    out: &mut SliceWriter<'_, Digest>,
) {
    match entries_per_leaf {
        1 => return hash_f128_hybrid_const::<DOMAIN, 1>(data, out),
        2 => return hash_f128_hybrid_const::<DOMAIN, 2>(data, out),
        4 => return hash_f128_hybrid_const::<DOMAIN, 4>(data, out),
        8 => return hash_f128_hybrid_const::<DOMAIN, 8>(data, out),
        16 => return hash_f128_hybrid_const::<DOMAIN, 16>(data, out),
        24 => return hash_f128_hybrid_const::<DOMAIN, 24>(data, out),
        32 => return hash_f128_hybrid_const::<DOMAIN, 32>(data, out),
        _ => {}
    }
    const RATE_WORDS: usize = 17;
    let total = out.len();
    let total_words = entries_per_leaf * 2;
    let len = entries_per_leaf * 16;
    let full_blocks = total_words / RATE_WORDS;
    let rem_words = total_words % RATE_WORDS;
    let base_u64 = data.as_ptr().cast::<u64>();
    let zero_v = vdupq_n_u64(0);
    let dom_v = vdupq_n_u64(u64::from(DOMAIN));
    let top_v = vdupq_n_u64(1u64 << 63);

    let mut index = 0usize;
    let triples = triple_prefix(total);
    while index < triples {
        #[cfg(feature = "test-utils")]
        binary_jolt_verifier::whir::work::simd_hashes(len, 3);
        let p0 = base_u64.add(index * total_words);
        let p1 = base_u64.add((index + 1) * total_words);
        let p2 = base_u64.add((index + 2) * total_words);

        let mut v = [zero_v; 25];
        let mut s = [0u64; 25];

        for block in 0..full_blocks {
            let off = block * RATE_WORDS;
            if block == 0 {
                absorb_u64_block_v::<true>(&mut v, p0, p1, RATE_WORDS);
                absorb_u64_block_s::<true>(&mut s, p2, RATE_WORDS);
            } else {
                absorb_u64_block_v::<false>(&mut v, p0.add(off), p1.add(off), RATE_WORDS);
                absorb_u64_block_s::<false>(&mut s, p2.add(off), RATE_WORDS);
            }
            permute_3w(&mut v, &mut s);
        }

        let tail_off = full_blocks * RATE_WORDS;
        if rem_words > 0 {
            if full_blocks == 0 {
                absorb_u64_block_v::<true>(&mut v, p0, p1, rem_words);
                absorb_u64_block_s::<true>(&mut s, p2, rem_words);
            } else {
                absorb_u64_block_v::<false>(&mut v, p0.add(tail_off), p1.add(tail_off), rem_words);
                absorb_u64_block_s::<false>(&mut s, p2.add(tail_off), rem_words);
            }
        }
        v[rem_words] = veorq_u64(v[rem_words], dom_v);
        v[16] = veorq_u64(v[16], top_v);
        s[rem_words] ^= u64::from(DOMAIN);
        s[16] ^= 1u64 << 63;
        permute_3w(&mut v, &mut s);

        let [d0, d1] = squeeze_v2(&v);
        let d2 = squeeze_s1(&s);
        out.write_chunk([d0, d1, d2]);
        index += 3;
    }

    while index + 2 <= total {
        #[cfg(feature = "test-utils")]
        binary_jolt_verifier::whir::work::simd_hashes(len, 2);
        let p0 = base_u64.add(index * total_words);
        let p1 = base_u64.add((index + 1) * total_words);
        let mut v = [zero_v; 25];
        for block in 0..full_blocks {
            let off = block * RATE_WORDS;
            if block == 0 {
                absorb_u64_block_v::<true>(&mut v, p0, p1, RATE_WORDS);
            } else {
                absorb_u64_block_v::<false>(&mut v, p0.add(off), p1.add(off), RATE_WORDS);
            }
            permute_2w(&mut v);
        }
        let tail_off = full_blocks * RATE_WORDS;
        if rem_words > 0 {
            if full_blocks == 0 {
                absorb_u64_block_v::<true>(&mut v, p0, p1, rem_words);
            } else {
                absorb_u64_block_v::<false>(&mut v, p0.add(tail_off), p1.add(tail_off), rem_words);
            }
        }
        v[rem_words] = veorq_u64(v[rem_words], dom_v);
        v[16] = veorq_u64(v[16], top_v);
        permute_2w(&mut v);
        out.write_chunk(squeeze_v2(&v));
        index += 2;
    }

    if index < total {
        let mut buf = vec![0u8; len];
        let leaf = &data[index * entries_per_leaf..(index + 1) * entries_per_leaf];
        for (value, dst) in leaf.iter().zip(buf.as_chunks_mut::<16>().0) {
            value.to_bytes_le(dst);
        }
        out.write_one(hash_leaf_in::<DOMAIN>(&buf));
    }
}

/// Hashes `out.len()` 64-byte Merkle parent pairs from `data` (`out.len() * 64` bytes)
/// using hybrid NEON SHA3 and scalar Keccak-f[1600].
///
/// # Safety
/// Caller must guarantee `sha3` feature support and `data.len() == out.len() * 64`.
#[target_feature(enable = "sha3")]
pub(super) unsafe fn hash_pairs_64_hybrid<const DOMAIN: u8>(
    data: &[u8],
    out: &mut SliceWriter<'_, Digest>,
) {
    let total = out.len();
    let base = data.as_ptr();
    let zero_v = vdupq_n_u64(0);
    let dom_v = vdupq_n_u64(u64::from(DOMAIN));
    let top_v = vdupq_n_u64(1u64 << 63);

    let mut index = 0usize;
    while total - index >= 5 && total - index != 6 {
        #[cfg(feature = "test-utils")]
        binary_jolt_verifier::whir::work::simd_hashes(64, 5);
        let p = base.add(index * 64);
        let mut a = [zero_v; 25];
        let mut b = [zero_v; 25];
        let mut s = [0u64; 25];
        absorb_bytes_block_v::<true>(&mut a, p, p.add(64), 8);
        absorb_bytes_block_v::<true>(&mut b, p.add(128), p.add(192), 8);
        absorb_bytes_block_s::<true>(&mut s, p.add(256), 8);
        a[8] = dom_v;
        b[8] = dom_v;
        a[16] = top_v;
        b[16] = top_v;
        s[8] = u64::from(DOMAIN);
        s[16] = 1u64 << 63;
        permute_5w(&mut a, &mut b, &mut s);
        out.write_chunk(squeeze_5w(&a, &b, &s));
        index += 5;
    }
    let triples = index + triple_prefix(total - index);
    while index < triples {
        #[cfg(feature = "test-utils")]
        binary_jolt_verifier::whir::work::simd_hashes(64, 3);
        let p0 = base.add(index * 64);
        let p1 = base.add((index + 1) * 64);
        let p2 = base.add((index + 2) * 64);

        let mut v = [zero_v; 25];
        let mut s = [0u64; 25];
        absorb_bytes_block_v::<true>(&mut v, p0, p1, 8);
        v[8] = dom_v;
        v[16] = top_v;
        absorb_bytes_block_s::<true>(&mut s, p2, 8);
        s[8] = u64::from(DOMAIN);
        s[16] = 1u64 << 63;

        permute_3w(&mut v, &mut s);
        let [d0, d1] = squeeze_v2(&v);
        let d2 = squeeze_s1(&s);
        out.write_chunk([d0, d1, d2]);
        index += 3;
    }

    while index + 2 <= total {
        #[cfg(feature = "test-utils")]
        binary_jolt_verifier::whir::work::simd_hashes(64, 2);
        let p0 = base.add(index * 64);
        let p1 = base.add((index + 1) * 64);
        let mut v = [zero_v; 25];
        absorb_bytes_block_v::<true>(&mut v, p0, p1, 8);
        v[8] = dom_v;
        v[16] = top_v;
        permute_2w(&mut v);
        out.write_chunk(squeeze_v2(&v));
        index += 2;
    }

    if index < total {
        out.write_one(hash_leaf_in::<DOMAIN>(&data[index * 64..(index + 1) * 64]));
    }
}

/// Hashes `out.len()` equal-width byte leaves whose byte length `len` is a
/// multiple of 8, using in-register 3-way Keccak-f[1600].
///
/// # Safety
/// Caller must guarantee `sha3` feature support, `len % 8 == 0`, and `data.len() == out.len() * len`.
#[target_feature(enable = "sha3")]
pub(super) unsafe fn hash_many_aligned_hybrid<const DOMAIN: u8>(
    data: &[u8],
    len: usize,
    out: &mut SliceWriter<'_, Digest>,
) {
    const RATE: usize = 136;
    const RATE_WORDS: usize = 17;
    if len == 64 {
        hash_pairs_64_hybrid::<DOMAIN>(data, out);
        return;
    }
    let total = out.len();
    let full_blocks = len / RATE;
    let rem_words = (len % RATE) / 8;
    let base = data.as_ptr();
    let zero_v = vdupq_n_u64(0);
    let dom_v = vdupq_n_u64(u64::from(DOMAIN));
    let top_v = vdupq_n_u64(1u64 << 63);

    let mut index = 0usize;
    let triples = triple_prefix(total);
    while index < triples {
        #[cfg(feature = "test-utils")]
        binary_jolt_verifier::whir::work::simd_hashes(len, 3);
        let p0 = base.add(index * len);
        let p1 = base.add((index + 1) * len);
        let p2 = base.add((index + 2) * len);

        let mut v = [zero_v; 25];
        let mut s = [0u64; 25];
        for block in 0..full_blocks {
            let off = block * RATE;
            if block == 0 {
                absorb_bytes_block_v::<true>(&mut v, p0, p1, RATE_WORDS);
                absorb_bytes_block_s::<true>(&mut s, p2, RATE_WORDS);
            } else {
                absorb_bytes_block_v::<false>(&mut v, p0.add(off), p1.add(off), RATE_WORDS);
                absorb_bytes_block_s::<false>(&mut s, p2.add(off), RATE_WORDS);
            }
            permute_3w(&mut v, &mut s);
        }
        let tail_off = full_blocks * RATE;
        if rem_words > 0 {
            if full_blocks == 0 {
                absorb_bytes_block_v::<true>(&mut v, p0, p1, rem_words);
                absorb_bytes_block_s::<true>(&mut s, p2, rem_words);
            } else {
                absorb_bytes_block_v::<false>(
                    &mut v,
                    p0.add(tail_off),
                    p1.add(tail_off),
                    rem_words,
                );
                absorb_bytes_block_s::<false>(&mut s, p2.add(tail_off), rem_words);
            }
        }
        v[rem_words] = veorq_u64(v[rem_words], dom_v);
        v[16] = veorq_u64(v[16], top_v);
        s[rem_words] ^= u64::from(DOMAIN);
        s[16] ^= 1u64 << 63;
        permute_3w(&mut v, &mut s);

        let [d0, d1] = squeeze_v2(&v);
        let d2 = squeeze_s1(&s);
        out.write_chunk([d0, d1, d2]);
        index += 3;
    }

    while index + 2 <= total {
        #[cfg(feature = "test-utils")]
        binary_jolt_verifier::whir::work::simd_hashes(len, 2);
        let p0 = base.add(index * len);
        let p1 = base.add((index + 1) * len);
        let mut v = [zero_v; 25];
        for block in 0..full_blocks {
            let off = block * RATE;
            if block == 0 {
                absorb_bytes_block_v::<true>(&mut v, p0, p1, RATE_WORDS);
            } else {
                absorb_bytes_block_v::<false>(&mut v, p0.add(off), p1.add(off), RATE_WORDS);
            }
            permute_2w(&mut v);
        }
        let tail_off = full_blocks * RATE;
        if rem_words > 0 {
            if full_blocks == 0 {
                absorb_bytes_block_v::<true>(&mut v, p0, p1, rem_words);
            } else {
                absorb_bytes_block_v::<false>(
                    &mut v,
                    p0.add(tail_off),
                    p1.add(tail_off),
                    rem_words,
                );
            }
        }
        v[rem_words] = veorq_u64(v[rem_words], dom_v);
        v[16] = veorq_u64(v[16], top_v);
        permute_2w(&mut v);
        out.write_chunk(squeeze_v2(&v));
        index += 2;
    }

    if index < total {
        out.write_one(hash_leaf_in::<DOMAIN>(
            &data[index * len..(index + 1) * len],
        ));
    }
}
