//! Lane-transposed selected digest with a 136-byte rate and SIMD field helpers.

#[cfg(any(
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ),
    all(target_arch = "x86_64", target_endian = "little"),
))]
use binary_jolt_keccak_f as backend;

use crate::parallel::SliceWriter;
use binary_jolt_verifier::hash_suite::HashSuite;
use binary_jolt_verifier::whir::{
    error::{checked_product, WhirError, WhirPart},
    merkle::{hash_leaf_in, Digest, KECCAK_DOMAIN, SHA3_DOMAIN},
};
use jolt_field::{CanonicalBytes, F128};
use std::any::TypeId;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(super) use crate::prefault::prefault_capacity;

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
mod keccak_arm;
pub(super) mod ntt;
pub(crate) mod pow;

/// Views `data` as `&[F128]` when `F` is `F128`.
#[inline(always)]
pub(super) fn as_f128_slice<F: 'static>(data: &[F]) -> Option<&[F128]> {
    if TypeId::of::<F>() == TypeId::of::<F128>() {
        // SAFETY: `TypeId` equality proves `F` and `F128` are the same type.
        Some(unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<F128>(), data.len()) })
    } else {
        None
    }
}

/// Views disjoint slices `a` and `b` as `&mut [F128]` when `F` is `F128`.
#[inline(always)]
pub(super) fn as_f128_pair_mut<'a, F: 'static>(
    a: &'a mut [F],
    b: &'a mut [F],
) -> Option<(&'a mut [F128], &'a mut [F128])> {
    if TypeId::of::<F>() == TypeId::of::<F128>() {
        // SAFETY: `TypeId` equality proves `F` and `F128` are the same type,
        // and `a` and `b` are already disjoint `&mut` borrows.
        unsafe {
            Some((
                std::slice::from_raw_parts_mut(a.as_mut_ptr().cast::<F128>(), a.len()),
                std::slice::from_raw_parts_mut(b.as_mut_ptr().cast::<F128>(), b.len()),
            ))
        }
    } else {
        None
    }
}

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
))]
mod lookup;
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
))]
pub(super) use lookup::phi_lookup;
#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_feature = "aes",
    target_endian = "little"
))]
pub(crate) use lookup::PreparedFactor;

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[inline(always)]
unsafe fn absorb_byte_pairs_neon<const FIRST: bool>(
    state: &mut [[u64; 2]; 25],
    p0: *const u8,
    p1: *const u8,
    pairs: usize,
) {
    use core::arch::aarch64::{
        veorq_u64, vld1q_u64, vld1q_u8, vreinterpretq_u64_u8, vst1q_u64, vtrn1q_u64, vtrn2q_u64,
    };
    for pair in 0..pairs {
        let off = pair * 16;
        let v0 = vreinterpretq_u64_u8(vld1q_u8(p0.add(off)));
        let v1 = vreinterpretq_u64_u8(vld1q_u8(p1.add(off)));
        let t0 = vtrn1q_u64(v0, v1);
        let t1 = vtrn2q_u64(v0, v1);
        if FIRST {
            vst1q_u64(state[2 * pair].as_mut_ptr(), t0);
            vst1q_u64(state[2 * pair + 1].as_mut_ptr(), t1);
        } else {
            let s0 = vld1q_u64(state[2 * pair].as_ptr());
            let s1 = vld1q_u64(state[2 * pair + 1].as_ptr());
            vst1q_u64(state[2 * pair].as_mut_ptr(), veorq_u64(s0, t0));
            vst1q_u64(state[2 * pair + 1].as_mut_ptr(), veorq_u64(s1, t1));
        }
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[inline(always)]
unsafe fn absorb_u64_pairs_neon<const FIRST: bool>(
    state: &mut [[u64; 2]; 25],
    p0: *const u64,
    p1: *const u64,
    pairs: usize,
) {
    use core::arch::aarch64::{veorq_u64, vld1q_u64, vst1q_u64, vtrn1q_u64, vtrn2q_u64};
    for pair in 0..pairs {
        let off = pair * 2;
        let v0 = vld1q_u64(p0.add(off));
        let v1 = vld1q_u64(p1.add(off));
        let t0 = vtrn1q_u64(v0, v1);
        let t1 = vtrn2q_u64(v0, v1);
        if FIRST {
            vst1q_u64(state[off].as_mut_ptr(), t0);
            vst1q_u64(state[off + 1].as_mut_ptr(), t1);
        } else {
            let s0 = vld1q_u64(state[off].as_ptr());
            let s1 = vld1q_u64(state[off + 1].as_ptr());
            vst1q_u64(state[off].as_mut_ptr(), veorq_u64(s0, t0));
            vst1q_u64(state[off + 1].as_mut_ptr(), veorq_u64(s1, t1));
        }
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[inline(always)]
unsafe fn squeeze_neon(state: &[[u64; 2]; 25]) -> [Digest; 2] {
    use core::arch::aarch64::{vld1q_u64, vreinterpretq_u8_u64, vst1q_u8, vtrn1q_u64, vtrn2q_u64};
    let s0 = vld1q_u64(state[0].as_ptr());
    let s1 = vld1q_u64(state[1].as_ptr());
    let s2 = vld1q_u64(state[2].as_ptr());
    let s3 = vld1q_u64(state[3].as_ptr());
    let mut out = [[0u8; 32]; 2];
    vst1q_u8(
        out[0].as_mut_ptr(),
        vreinterpretq_u8_u64(vtrn1q_u64(s0, s1)),
    );
    vst1q_u8(
        out[1].as_mut_ptr(),
        vreinterpretq_u8_u64(vtrn2q_u64(s0, s1)),
    );
    vst1q_u8(
        out[0].as_mut_ptr().add(16),
        vreinterpretq_u8_u64(vtrn1q_u64(s2, s3)),
    );
    vst1q_u8(
        out[1].as_mut_ptr().add(16),
        vreinterpretq_u8_u64(vtrn2q_u64(s2, s3)),
    );
    out
}

#[cfg(any(
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ),
    all(target_arch = "x86_64", target_endian = "little"),
))]
#[inline(always)]
fn squeeze_lanes<const WIDTH: usize>(state: &[[u64; WIDTH]; 25]) -> [Digest; WIDTH] {
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    if WIDTH == 2 {
        // SAFETY: `WIDTH == 2` guarantees `state` has layout `[[u64; 2]; 25]`
        // and `[Digest; 2]` has identical layout to `[Digest; WIDTH]`.
        return unsafe {
            let st = &*(&raw const *state).cast::<[[u64; 2]; 25]>();
            let pair = squeeze_neon(st);
            (&raw const pair).cast::<[Digest; WIDTH]>().read()
        };
    }
    let mut digests = [[0u8; 32]; WIDTH];
    for (lane, digest) in digests.iter_mut().enumerate() {
        for (word, bytes) in digest.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            bytes.copy_from_slice(&state[word][lane].to_le_bytes());
        }
    }
    digests
}

#[cfg(any(
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ),
    all(target_arch = "x86_64", target_endian = "little"),
))]
#[inline(always)]
fn absorb_byte_rate<const WIDTH: usize>(
    state: &mut [[u64; WIDTH]; 25],
    data: &[u8],
    group: usize,
    len: usize,
    offset: usize,
    first: bool,
) {
    #[expect(
        clippy::needless_range_loop,
        reason = "lane indexes the inner transposed dimension of state[word][lane]"
    )]
    for lane in 0..WIDTH {
        let start = (group * WIDTH + lane) * len + offset;
        let ptr = data[start..start + 136].as_ptr();
        for word in 0..17 {
            // SAFETY: `start + 136 <= data.len()` and `word * 8 + 8 <= 136`.
            let value = unsafe { ptr.add(word * 8).cast::<u64>().read_unaligned() };
            if first {
                state[word][lane] = value;
            } else {
                state[word][lane] ^= value;
            }
        }
    }
}

#[cfg(any(
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ),
    all(target_arch = "x86_64", target_endian = "little"),
))]
#[inline(always)]
fn hash_many_with<const WIDTH: usize, const DOMAIN: u8>(
    data: &[u8],
    len: usize,
    out: &mut SliceWriter<'_, Digest>,
    permute: impl Fn(&mut [[u64; WIDTH]; 25]),
) -> Result<(), WhirError> {
    const RATE: usize = 136;
    let total = out.len();
    let groups = total / WIDTH;
    let batched = groups * WIDTH;
    let full_blocks = len / RATE;
    let remaining = len % RATE;
    for group in 0..groups {
        #[cfg(feature = "test-utils")]
        binary_jolt_verifier::whir::work::simd_hashes(len, WIDTH);
        let mut state = [[0u64; WIDTH]; 25];
        for block in 0..full_blocks {
            #[cfg(all(
                target_arch = "aarch64",
                target_feature = "neon",
                target_endian = "little"
            ))]
            if WIDTH == 2 {
                let s0 = (group * 2) * len + block * RATE;
                let s1 = (group * 2 + 1) * len + block * RATE;
                // SAFETY: `WIDTH == 2` matches `[[u64; 2]; 25]`; `s0 + RATE` and
                // `s1 + RATE` are within `data`.
                unsafe {
                    let st = &mut *(&raw mut state).cast::<[[u64; 2]; 25]>();
                    let p0 = data.as_ptr().add(s0);
                    let p1 = data.as_ptr().add(s1);
                    if block == 0 {
                        absorb_byte_pairs_neon::<true>(st, p0, p1, 8);
                        st[16][0] = p0.add(128).cast::<u64>().read_unaligned();
                        st[16][1] = p1.add(128).cast::<u64>().read_unaligned();
                    } else {
                        absorb_byte_pairs_neon::<false>(st, p0, p1, 8);
                        st[16][0] ^= p0.add(128).cast::<u64>().read_unaligned();
                        st[16][1] ^= p1.add(128).cast::<u64>().read_unaligned();
                    }
                }
            } else {
                absorb_byte_rate(&mut state, data, group, len, block * RATE, block == 0);
            }
            #[cfg(not(all(
                target_arch = "aarch64",
                target_feature = "neon",
                target_endian = "little"
            )))]
            absorb_byte_rate(&mut state, data, group, len, block * RATE, block == 0);
            #[cfg(feature = "test-utils")]
            binary_jolt_verifier::whir::work::permutations(WIDTH);
            permute(&mut state);
        }
        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ))]
        let handled_tail = if WIDTH == 2 && remaining.is_multiple_of(8) {
            let s0 = (group * 2) * len + len - remaining;
            let s1 = (group * 2 + 1) * len + len - remaining;
            let pairs = remaining / 16;
            // SAFETY: `WIDTH == 2` matches `[[u64; 2]; 25]`; `s0 + remaining` and
            // `s1 + remaining` are within `data`.
            unsafe {
                let st = &mut *(&raw mut state).cast::<[[u64; 2]; 25]>();
                let p0 = data.as_ptr().add(s0);
                let p1 = data.as_ptr().add(s1);
                if full_blocks == 0 {
                    absorb_byte_pairs_neon::<true>(st, p0, p1, pairs);
                    if remaining % 16 == 8 {
                        st[2 * pairs][0] = p0.add(pairs * 16).cast::<u64>().read_unaligned();
                        st[2 * pairs][1] = p1.add(pairs * 16).cast::<u64>().read_unaligned();
                    }
                } else {
                    absorb_byte_pairs_neon::<false>(st, p0, p1, pairs);
                    if remaining % 16 == 8 {
                        st[2 * pairs][0] ^= p0.add(pairs * 16).cast::<u64>().read_unaligned();
                        st[2 * pairs][1] ^= p1.add(pairs * 16).cast::<u64>().read_unaligned();
                    }
                }
                st[remaining / 8][0] ^= u64::from(DOMAIN);
                st[remaining / 8][1] ^= u64::from(DOMAIN);
                st[16][0] ^= 1 << 63;
                st[16][1] ^= 1 << 63;
            }
            true
        } else {
            false
        };
        #[cfg(not(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        )))]
        let handled_tail = false;
        if !handled_tail {
            #[expect(
                clippy::needless_range_loop,
                reason = "lane indexes the inner transposed dimension of state[word][lane]"
            )]
            for lane in 0..WIDTH {
                let start = (group * WIDTH + lane) * len + len - remaining;
                let tail = &data[start..start + remaining];
                let ptr = tail.as_ptr();
                let words = remaining / 8;
                for word in 0..words {
                    // SAFETY: `word * 8 + 8 <= remaining == tail.len()`.
                    let value = unsafe { ptr.add(word * 8).cast::<u64>().read_unaligned() };
                    if full_blocks == 0 {
                        state[word][lane] = value;
                    } else {
                        state[word][lane] ^= value;
                    }
                }
                let mut last = u64::from(DOMAIN) << (8 * (remaining % 8));
                for (byte, value) in tail[words * 8..].iter().enumerate() {
                    last |= u64::from(*value) << (8 * byte);
                }
                state[words][lane] ^= last;
                state[RATE / 8 - 1][lane] ^= 1 << 63;
            }
        }
        #[cfg(feature = "test-utils")]
        binary_jolt_verifier::whir::work::permutations(WIDTH);
        permute(&mut state);
        out.write_chunk(squeeze_lanes(&state));
    }
    for index in batched..total {
        out.write_one(hash_leaf_in::<DOMAIN>(
            &data[index * len..(index + 1) * len],
        ));
    }
    Ok(())
}

#[cfg(any(
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ),
    all(target_arch = "x86_64", target_endian = "little"),
))]
#[inline(always)]
fn absorb_f128_block_u64<const WIDTH: usize>(
    state: &mut [[u64; WIDTH]; 25],
    data: &[F128],
    group: usize,
    entries_per_leaf: usize,
    base_word: usize,
    first: bool,
) {
    let base_ptr = data.as_ptr().cast::<u64>();
    let leaf_words = entries_per_leaf * 2;
    #[expect(
        clippy::needless_range_loop,
        reason = "lane indexes the inner transposed dimension of state[word][lane]"
    )]
    for lane in 0..WIDTH {
        let leaf_offset = (group * WIDTH + lane) * leaf_words + base_word;
        // SAFETY: `F128` is `#[repr(transparent)]` over little-endian `u128` (two `u64`s);
        // `leaf_offset + 17 <= data.len() * 2`.
        unsafe {
            let ptr = base_ptr.add(leaf_offset);
            for word in 0..17 {
                let v = *ptr.add(word);
                if first {
                    state[word][lane] = v;
                } else {
                    state[word][lane] ^= v;
                }
            }
        }
    }
}

#[cfg(any(
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ),
    all(target_arch = "x86_64", target_endian = "little"),
))]
#[inline(always)]
fn absorb_f128_tail_u64<const WIDTH: usize, const DOMAIN: u8>(
    state: &mut [[u64; WIDTH]; 25],
    data: &[F128],
    group: usize,
    entries_per_leaf: usize,
    base_word: usize,
    rem_words: usize,
    first: bool,
) {
    let base_ptr = data.as_ptr().cast::<u64>();
    let leaf_words = entries_per_leaf * 2;
    #[expect(
        clippy::needless_range_loop,
        reason = "lane indexes the inner transposed dimension of state[word][lane]"
    )]
    for lane in 0..WIDTH {
        let leaf_offset = (group * WIDTH + lane) * leaf_words + base_word;
        // SAFETY: `F128` is `#[repr(transparent)]` over little-endian `u128` (two `u64`s);
        // `leaf_offset + rem_words <= data.len() * 2`.
        unsafe {
            let ptr = base_ptr.add(leaf_offset);
            for word in 0..rem_words {
                let v = *ptr.add(word);
                if first {
                    state[word][lane] = v;
                } else {
                    state[word][lane] ^= v;
                }
            }
        }
        state[rem_words][lane] ^= u64::from(DOMAIN);
        state[16][lane] ^= 1 << 63;
    }
}

#[cfg(any(
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ),
    all(target_arch = "x86_64", target_endian = "little"),
))]
#[inline(always)]
fn hash_f128_with<const WIDTH: usize, const DOMAIN: u8>(
    data: &[F128],
    entries_per_leaf: usize,
    out: &mut SliceWriter<'_, Digest>,
    permute: impl Fn(&mut [[u64; WIDTH]; 25]),
) -> Result<(), WhirError> {
    const RATE_WORDS: usize = 17;
    let total = out.len();
    let total_words = entries_per_leaf * 2;
    let len = entries_per_leaf * 16;
    let full_blocks = total_words / RATE_WORDS;
    let rem_words = total_words % RATE_WORDS;
    let groups = total / WIDTH;
    let batched = groups * WIDTH;
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    let base_u64 = data.as_ptr().cast::<u64>();
    for group in 0..groups {
        #[cfg(feature = "test-utils")]
        binary_jolt_verifier::whir::work::simd_hashes(len, WIDTH);
        let mut state = [[0u64; WIDTH]; 25];
        for block in 0..full_blocks {
            let base_word = block * RATE_WORDS;
            #[cfg(all(
                target_arch = "aarch64",
                target_feature = "neon",
                target_endian = "little"
            ))]
            if WIDTH == 2 {
                // SAFETY: `WIDTH == 2` matches `[[u64; 2]; 25]`; `F128` is little-endian `[u64; 2]`;
                // `base_word + 17 <= total_words`.
                unsafe {
                    let st = &mut *(&raw mut state).cast::<[[u64; 2]; 25]>();
                    let p0 = base_u64.add((group * 2) * total_words + base_word);
                    let p1 = base_u64.add((group * 2 + 1) * total_words + base_word);
                    if block == 0 {
                        absorb_u64_pairs_neon::<true>(st, p0, p1, 8);
                        st[16][0] = *p0.add(16);
                        st[16][1] = *p1.add(16);
                    } else {
                        absorb_u64_pairs_neon::<false>(st, p0, p1, 8);
                        st[16][0] ^= *p0.add(16);
                        st[16][1] ^= *p1.add(16);
                    }
                }
            } else {
                absorb_f128_block_u64(
                    &mut state,
                    data,
                    group,
                    entries_per_leaf,
                    base_word,
                    block == 0,
                );
            }
            #[cfg(not(all(
                target_arch = "aarch64",
                target_feature = "neon",
                target_endian = "little"
            )))]
            absorb_f128_block_u64(
                &mut state,
                data,
                group,
                entries_per_leaf,
                base_word,
                block == 0,
            );
            #[cfg(feature = "test-utils")]
            binary_jolt_verifier::whir::work::permutations(WIDTH);
            permute(&mut state);
        }
        let base_word = full_blocks * RATE_WORDS;
        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ))]
        if WIDTH == 2 {
            // SAFETY: `WIDTH == 2` matches `[[u64; 2]; 25]`; `F128` is little-endian `[u64; 2]`;
            // `base_word + rem_words == total_words`.
            unsafe {
                let st = &mut *(&raw mut state).cast::<[[u64; 2]; 25]>();
                if entries_per_leaf == 1 {
                    use core::arch::aarch64::{vld2q_u64, vst1q_u64};
                    let pair = vld2q_u64(base_u64.add((group * 2) * 2));
                    vst1q_u64(st[0].as_mut_ptr(), pair.0);
                    vst1q_u64(st[1].as_mut_ptr(), pair.1);
                } else if rem_words > 0 {
                    let p0 = base_u64.add((group * 2) * total_words + base_word);
                    let p1 = base_u64.add((group * 2 + 1) * total_words + base_word);
                    let pairs = rem_words / 2;
                    if full_blocks == 0 {
                        absorb_u64_pairs_neon::<true>(st, p0, p1, pairs);
                        if rem_words & 1 != 0 {
                            st[2 * pairs][0] = *p0.add(2 * pairs);
                            st[2 * pairs][1] = *p1.add(2 * pairs);
                        }
                    } else {
                        absorb_u64_pairs_neon::<false>(st, p0, p1, pairs);
                        if rem_words & 1 != 0 {
                            st[2 * pairs][0] ^= *p0.add(2 * pairs);
                            st[2 * pairs][1] ^= *p1.add(2 * pairs);
                        }
                    }
                }
                st[rem_words][0] ^= u64::from(DOMAIN);
                st[rem_words][1] ^= u64::from(DOMAIN);
                st[16][0] ^= 1 << 63;
                st[16][1] ^= 1 << 63;
            }
        } else {
            absorb_f128_tail_u64::<WIDTH, DOMAIN>(
                &mut state,
                data,
                group,
                entries_per_leaf,
                base_word,
                rem_words,
                full_blocks == 0,
            );
        }
        #[cfg(not(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        )))]
        absorb_f128_tail_u64::<WIDTH, DOMAIN>(
            &mut state,
            data,
            group,
            entries_per_leaf,
            base_word,
            rem_words,
            full_blocks == 0,
        );
        #[cfg(feature = "test-utils")]
        binary_jolt_verifier::whir::work::permutations(WIDTH);
        permute(&mut state);
        out.write_chunk(squeeze_lanes(&state));
    }
    if batched < total {
        let mut buf = vec![0u8; len];
        for index in batched..total {
            let leaf = &data[index * entries_per_leaf..(index + 1) * entries_per_leaf];
            for (value, dst) in leaf.iter().zip(buf.as_chunks_mut::<16>().0) {
                value.to_bytes_le(dst);
            }
            out.write_one(hash_leaf_in::<DOMAIN>(&buf));
        }
    }
    Ok(())
}

/// Hashes `out.len()` `F128` leaves of `entries_per_leaf` elements each directly
/// from `data`, skipping intermediate canonical byte serialization.
#[inline]
pub(super) fn hash_f128_leaves(
    suite: HashSuite,
    data: &[F128],
    entries_per_leaf: usize,
    out: &mut SliceWriter<'_, Digest>,
) -> Result<(), WhirError> {
    match suite {
        HashSuite::Sha3_256 => hash_f128_in::<SHA3_DOMAIN>(data, entries_per_leaf, out),
        HashSuite::Keccak256 => hash_f128_in::<KECCAK_DOMAIN>(data, entries_per_leaf, out),
    }
}

#[inline]
fn hash_f128_in<const DOMAIN: u8>(
    data: &[F128],
    entries_per_leaf: usize,
    out: &mut SliceWriter<'_, Digest>,
) -> Result<(), WhirError> {
    let expected = checked_product(WhirPart::Leaves, &[entries_per_leaf, out.len()])?;
    let _ = checked_product(WhirPart::Leaves, &[entries_per_leaf, 16])?;
    if data.len() != expected {
        return Err(WhirError::Shape {
            part: WhirPart::Leaves,
            expected,
            actual: data.len(),
        });
    }
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    if keccak_arm::sha3_available() {
        // SAFETY: `sha3_available()` verified ARMv8.2-SHA3 support and `data.len() == expected`.
        unsafe {
            match entries_per_leaf {
                16 => keccak_arm::hash_f128_hybrid::<DOMAIN>(data, 16, out),
                24 => keccak_arm::hash_f128_hybrid::<DOMAIN>(data, 24, out),
                32 => keccak_arm::hash_f128_hybrid::<DOMAIN>(data, 32, out),
                _ => keccak_arm::hash_f128_hybrid::<DOMAIN>(data, entries_per_leaf, out),
            }
        }
        return Ok(());
    }
    #[cfg(any(
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ),
        all(target_arch = "x86_64", target_endian = "little"),
    ))]
    {
        match entries_per_leaf {
            16 => {
                hash_f128_with::<{ backend::VECTOR_LEN }, DOMAIN>(data, 16, out, backend::permute)
            }
            24 => {
                hash_f128_with::<{ backend::VECTOR_LEN }, DOMAIN>(data, 24, out, backend::permute)
            }
            32 => {
                hash_f128_with::<{ backend::VECTOR_LEN }, DOMAIN>(data, 32, out, backend::permute)
            }
            _ => hash_f128_with::<{ backend::VECTOR_LEN }, DOMAIN>(
                data,
                entries_per_leaf,
                out,
                backend::permute,
            ),
        }
    }
    #[cfg(not(any(
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ),
        all(target_arch = "x86_64", target_endian = "little"),
    )))]
    {
        let mut buf = vec![0u8; entries_per_leaf * 16];
        out.write_all_with(|index| {
            let leaf = &data[index * entries_per_leaf..(index + 1) * entries_per_leaf];
            for (value, dst) in leaf.iter().zip(buf.as_chunks_mut::<16>().0) {
                value.to_bytes_le(dst);
            }
            hash_leaf_in::<DOMAIN>(&buf)
        });
        Ok(())
    }
}

/// Hashes `out.len()` leaves of `len` bytes each from `data` under `suite`.
#[inline]
pub(super) fn hash_many(
    suite: HashSuite,
    data: &[u8],
    len: usize,
    out: &mut SliceWriter<'_, Digest>,
) -> Result<(), WhirError> {
    match suite {
        HashSuite::Sha3_256 => hash_many_in::<SHA3_DOMAIN>(data, len, out),
        HashSuite::Keccak256 => hash_many_in::<KECCAK_DOMAIN>(data, len, out),
    }
}

#[inline]
fn hash_many_in<const DOMAIN: u8>(
    data: &[u8],
    len: usize,
    out: &mut SliceWriter<'_, Digest>,
) -> Result<(), WhirError> {
    let expected = checked_product(WhirPart::Leaves, &[len, out.len()])?;
    if data.len() != expected {
        return Err(WhirError::Shape {
            part: WhirPart::Leaves,
            expected,
            actual: data.len(),
        });
    }
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    if len.is_multiple_of(8) && keccak_arm::sha3_available() {
        // SAFETY: `sha3_available()` verified ARMv8.2-SHA3, `len` is a multiple of 8,
        // and `data.len() == expected`.
        unsafe {
            match len {
                64 => keccak_arm::hash_pairs_64_hybrid::<DOMAIN>(data, out),
                384 => keccak_arm::hash_many_aligned_hybrid::<DOMAIN>(data, 384, out),
                512 => keccak_arm::hash_many_aligned_hybrid::<DOMAIN>(data, 512, out),
                _ => keccak_arm::hash_many_aligned_hybrid::<DOMAIN>(data, len, out),
            }
        }
        return Ok(());
    }
    #[cfg(any(
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ),
        all(target_arch = "x86_64", target_endian = "little"),
    ))]
    {
        match len {
            64 => {
                hash_many_with::<{ backend::VECTOR_LEN }, DOMAIN>(data, 64, out, backend::permute)
            }
            384 => {
                hash_many_with::<{ backend::VECTOR_LEN }, DOMAIN>(data, 384, out, backend::permute)
            }
            512 => {
                hash_many_with::<{ backend::VECTOR_LEN }, DOMAIN>(data, 512, out, backend::permute)
            }
            _ => {
                hash_many_with::<{ backend::VECTOR_LEN }, DOMAIN>(data, len, out, backend::permute)
            }
        }
    }
    #[cfg(not(any(
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ),
        all(target_arch = "x86_64", target_endian = "little"),
    )))]
    {
        out.write_all_with(|index| hash_leaf_in::<DOMAIN>(&data[index * len..(index + 1) * len]));
        Ok(())
    }
}

pub(super) fn hash_pairs(
    suite: HashSuite,
    read: &[Digest],
    out: &mut SliceWriter<'_, Digest>,
) -> Result<(), WhirError> {
    #[cfg(feature = "test-utils")]
    let _work_guard = binary_jolt_verifier::whir::work::node_hashes();
    let expected = checked_product(WhirPart::Digests, &[2, out.len()])?;
    if read.len() != expected {
        return Err(WhirError::Shape {
            part: WhirPart::Digests,
            expected,
            actual: read.len(),
        });
    }
    let bytes = checked_product(WhirPart::Digests, &[read.len(), 32])?;
    // SAFETY: [u8;32] has byte alignment and no padding; read is initialized for exactly bytes bytes.
    // This changes no byte order and borrows only immutable digest storage.
    let data = unsafe { std::slice::from_raw_parts(read.as_ptr().cast(), bytes) };
    hash_many(suite, data, 64, out)
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests assert valid batched inputs")]
mod tests {
    use super::{hash_many, hash_pairs};
    use crate::parallel::UninitTreeBuf;
    use binary_jolt_verifier::hash_suite::HashSuite;
    use binary_jolt_verifier::whir::{
        error::{WhirError, WhirPart},
        merkle::{hash_leaf, Digest},
    };

    fn run_hash_many(
        suite: HashSuite,
        data: &[u8],
        len: usize,
        count: usize,
    ) -> Result<Vec<Digest>, WhirError> {
        let mut buf = UninitTreeBuf::new(count)?;
        buf.fill_next(count, |_, out| hash_many(suite, data, len, out))?;
        buf.into_vec()
    }

    fn run_hash_pairs(
        suite: HashSuite,
        children: &[Digest],
        count: usize,
    ) -> Result<Vec<Digest>, WhirError> {
        let mut buf = UninitTreeBuf::new(count)?;
        buf.fill_next(count, |_, out| hash_pairs(suite, children, out))?;
        buf.into_vec()
    }

    // keep: (c) batched hashes against the verifier hash across block boundaries in both suites
    #[test]
    fn batched_hashes_match_definition_every_count_and_ragged_tail() {
        let mut seed = 0xcafe_0123_4567_89abu64;
        for (suite, count) in HashSuite::ALL.into_iter().flat_map(|suite| {
            (0..=33)
                .chain([63, 65, 1023, 1024, 1025])
                .map(move |count| (suite, count))
        }) {
            for len in [
                0, 1, 3, 16, 63, 64, 65, 135, 136, 137, 192, 271, 272, 273, 384, 512, 513, 1024,
            ] {
                for pattern in 0..4 {
                    let mut input = vec![0; count * len + 1];
                    for byte in &mut input[1..] {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        *byte = match pattern {
                            0 => 0,
                            1 => 255,
                            2 => 0x80 ^ (seed as u8 & 1),
                            _ => seed as u8,
                        };
                    }
                    let data = &input[1..];
                    let output = run_hash_many(suite, data, len, count).unwrap();
                    for (i, digest) in output.iter().enumerate() {
                        assert_eq!(*digest, hash_leaf(suite, &data[i * len..(i + 1) * len]));
                    }
                    if len == 64 {
                        let children: Vec<Digest> = data.as_chunks::<32>().0.to_vec();
                        let parents = run_hash_pairs(suite, &children, count).unwrap();
                        assert_eq!(parents, output);
                    }
                }
            }
        }
    }

    // keep: (e) batched hashing rejects malformed dimensions and overflow
    #[test]
    fn batched_boundaries_report_typed_shape_and_overflow() {
        assert_eq!(
            run_hash_many(HashSuite::Sha3_256, &[], 512, 1),
            Err(WhirError::Shape {
                part: WhirPart::Leaves,
                expected: 512,
                actual: 0
            })
        );
        assert_eq!(
            run_hash_many(HashSuite::Sha3_256, &[], usize::MAX, 2),
            Err(WhirError::LengthOverflow {
                part: WhirPart::Leaves
            })
        );
        assert_eq!(
            run_hash_pairs(HashSuite::Sha3_256, &[[0; 32]], 1),
            Err(WhirError::Shape {
                part: WhirPart::Digests,
                expected: 2,
                actual: 1
            })
        );
    }

    mod published_fixtures {
        use super::*;

        // keep: (d) SIMD hashing against published SHA3-256 and Keccak-256 digest vectors
        #[test]
        fn published_vectors_run_through_full_simd_batches() {
            for (suite, input, hex) in [
                (
                    HashSuite::Sha3_256,
                    &b""[..],
                    "a7ffc6f8bf1ed76651c14756a061d662f580ff4de43b49fa82d80a4b80f8434a",
                ),
                (
                    HashSuite::Sha3_256,
                    &b"abc"[..],
                    "3a985da74fe225b2045c172d6bd390bd855f086e3e9d525b46bfe24511431532",
                ),
                (
                    HashSuite::Keccak256,
                    &b""[..],
                    "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470",
                ),
                (
                    HashSuite::Keccak256,
                    &b"abc"[..],
                    "4e03657aea45a94fc7d47ba826c8d667c0d1e6e33a64a036ec44f58fa12d6c45",
                ),
            ] {
                let digits: Vec<u8> = hex.chars().map(|c| c.to_digit(16).unwrap() as u8).collect();
                let expected: Digest =
                    std::array::from_fn(|i| digits[2 * i] * 16 + digits[2 * i + 1]);
                let output = run_hash_many(suite, &input.repeat(16), input.len(), 16).unwrap();
                assert_eq!(output, [expected; 16]);
            }
        }
    }
}
