//! Parallel SIMD proof-of-work search over [`PreparedPow`].

use crate::backend::GrindSearch;
use binary_jolt_keccak_f::VECTOR_LEN;
use binary_jolt_transcript::PreparedPow;
use binary_jolt_verifier::grinding::GrindBits;
use std::sync::atomic::{AtomicU64, Ordering};

const SERIAL_BITS_MAX: u32 = 12;
const SMALL_CHUNK: u64 = 1600;
const LARGE_CHUNK: u64 = 3200;
const CHECK_STRIDE: u64 = 400;

/// Finds the least nonce in `0..bits.nonce_bound()` satisfying `bits` trailing
/// zero bits on the Keccak-f[1600] check word, or declines if unsupported.
pub(crate) fn search(pow: &PreparedPow, bits: GrindBits) -> GrindSearch {
    let nonce_idx = pow.nonce_word_index();
    let bound = bits.nonce_bound();
    if nonce_idx >= 16 || bound > u64::from(u32::MAX) + 1 {
        return GrindSearch::Declined;
    }
    let mask = (1u64 << bits.get()) - 1;
    let found = search_domain(pow, nonce_idx, bound, mask, u32::from(bits.get()));
    GrindSearch::Answered(found.map(|n| n as u32))
}

#[cfg(target_arch = "x86_64")]
pub(super) mod x86;

#[cfg(any(
    target_arch = "x86_64",
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    )
))]
mod constants {
    pub(super) const RHO_RIGHT: [i32; 25] = [
        0, 63, 2, 36, 37, 28, 20, 58, 9, 44, 61, 54, 21, 39, 25, 23, 19, 49, 43, 56, 46, 62, 3, 8,
        50,
    ];

    pub(super) const RC_U64: [u64; 24] = [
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
}

fn search_domain(
    pow: &PreparedPow,
    nonce_idx: usize,
    bound: u64,
    mask: u64,
    bits: u32,
) -> Option<u64> {
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    if sha3_available() {
        use arm_sha3::Precomputed;
        let pre = Precomputed::new(pow.lanes(), nonce_idx);
        return run_parallel(bound, bits, |start, end, best| {
            // SAFETY: `sha3_available()` verified ARMv8.2-SHA3 support.
            unsafe { arm_sha3::search_range(pow, &pre, start, end, mask, best) }
        });
    }

    #[cfg(target_arch = "x86_64")]
    if super::x86::avx512() || is_x86_feature_detected!("avx2") {
        use x86::Initial;
        let pre = Initial::new(pow);
        return run_parallel(bound, bits, |start, end, best| {
            if super::x86::avx512() {
                // SAFETY: AVX-512F is enabled or detected.
                unsafe { x86::search8(pow, &pre, start, end, mask, best) }
            } else {
                // SAFETY: the outer condition verified AVX2.
                unsafe { x86::search4(pow, &pre, start, end, mask, best) }
            }
        });
    }

    run_parallel(bound, bits, |start, end, best| {
        search_range_portable(pow, nonce_idx, start, end, mask, best)
    })
}

fn run_parallel(
    bound: u64,
    bits: u32,
    scan: impl Fn(u64, u64, &AtomicU64) -> Option<u64> + Sync,
) -> Option<u64> {
    let best = AtomicU64::new(bound);
    if bits <= SERIAL_BITS_MAX || rayon::current_num_threads() <= 1 {
        return scan(0, bound, &best);
    }
    let chunk = if bits <= 15 { SMALL_CHUNK } else { LARGE_CHUNK };
    let next = AtomicU64::new(0);
    let _ = rayon::broadcast(|_| loop {
        let start = next.fetch_add(chunk, Ordering::Relaxed);
        let limit = best.load(Ordering::Relaxed);
        if start >= limit {
            break;
        }
        let end = start.saturating_add(chunk).min(limit);
        if let Some(found) = scan(start, end, &best) {
            let _ = best.fetch_min(found, Ordering::Relaxed);
            break;
        }
    });
    let found = best.load(Ordering::Relaxed);
    (found < bound).then_some(found)
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[inline(always)]
fn sha3_available() -> bool {
    #[cfg(target_feature = "sha3")]
    {
        true
    }
    #[cfg(not(target_feature = "sha3"))]
    {
        std::arch::is_aarch64_feature_detected!("sha3")
    }
}

#[cfg(feature = "test-utils")]
fn trace_batch<const WIDTH: usize>(
    pow: &PreparedPow,
    nonce_idx: usize,
    n: u64,
    state: &[[u64; WIDTH]; 25],
) {
    let lanes = pow.lanes();
    for (offset, _) in state[0].iter().enumerate() {
        let mut input = *lanes;
        input[nonce_idx] = n.saturating_add(offset as u64);
        let output = core::array::from_fn(|lane| state[lane][offset]);
        pow.trace_candidate(input, output);
    }
}

fn search_range_portable(
    pow: &PreparedPow,
    nonce_idx: usize,
    start: u64,
    mut end: u64,
    mask: u64,
    best: &AtomicU64,
) -> Option<u64> {
    let lanes = pow.lanes();
    let mut n = start;
    let mut next_check = start.saturating_add(CHECK_STRIDE);
    while n < end {
        if n >= next_check {
            end = end.min(best.load(Ordering::Relaxed));
            if n >= end {
                return None;
            }
            next_check = n.saturating_add(CHECK_STRIDE);
        }
        let mut state = lanes.map(|word| [word; VECTOR_LEN]);
        let nonces = &mut state[nonce_idx];
        for (offset, slot) in nonces.iter_mut().enumerate() {
            *slot = n.saturating_add(offset as u64);
        }
        binary_jolt_keccak_f::permute(&mut state);
        #[cfg(feature = "test-utils")]
        trace_batch(pow, nonce_idx, n, &state);
        let rem = (end - n).min(VECTOR_LEN as u64) as usize;
        for (offset, &word) in state[0][..rem].iter().enumerate() {
            if (word & mask) == 0 {
                return Some(n + offset as u64);
            }
        }
        n = n.saturating_add(VECTOR_LEN as u64);
    }
    None
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
mod arm_sha3 {
    use super::CHECK_STRIDE;
    use binary_jolt_transcript::PreparedPow;
    use core::arch::aarch64::{
        uint64x2_t, vaddq_u64, vbcaxq_u64, vdupq_n_u64, veor3q_u64, veorq_u64, vgetq_lane_u64,
        vld1q_u64, vrax1q_u64, vxarq_u64,
    };
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::constants::{RC_U64, RHO_RIGHT};

    /// Round-0 constants for a fixed base state and nonce lane index.
    ///
    /// For columns `x_plus = (nx + 1) % 5`, `x_minus = (nx + 4) % 5`, and lane
    /// `(nx, ny)`, `r0_pre` stores the pre-XORed base word before combining with
    /// `nonce` (or `rotl1(nonce)`) and rotating. All other 14 lanes hold their
    /// final post-theta-rho values.
    pub(super) struct Precomputed {
        r0_pre: [[u64; 5]; 5],
        nx: usize,
        ny: usize,
    }

    impl Precomputed {
        pub(super) fn new(base: &[u64; 25], nonce_idx: usize) -> Self {
            let nx = nonce_idx % 5;
            let ny = nonce_idx / 5;
            let x_plus = (nx + 1) % 5;
            let x_minus = (nx + 4) % 5;
            let mut c = [0u64; 5];
            for x in 0..5 {
                c[x] = base[x] ^ base[x + 5] ^ base[x + 10] ^ base[x + 15] ^ base[x + 20];
            }
            let c_rest = c[nx] ^ base[nonce_idx];
            let d_nx = c[x_minus] ^ c[x_plus].rotate_left(1);
            let c_plus_const = c_rest ^ c[(nx + 2) % 5].rotate_left(1);
            let c_minus_const = c[(nx + 3) % 5] ^ c_rest.rotate_left(1);

            let mut r0_pre = [[0u64; 5]; 5];
            for (y, row) in r0_pre.iter_mut().enumerate() {
                for (x, slot) in row.iter_mut().enumerate() {
                    let idx = 5 * y + x;
                    *slot = if x == x_plus {
                        base[idx] ^ c_plus_const
                    } else if x == x_minus {
                        base[idx] ^ c_minus_const
                    } else if x == nx && y == ny {
                        d_nx
                    } else {
                        let d_const = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
                        (base[idx] ^ d_const).rotate_right(RHO_RIGHT[idx] as u32)
                    };
                }
            }
            Self { r0_pre, nx, ny }
        }
    }

    #[target_feature(enable = "sha3")]
    #[inline]
    unsafe fn xar<const R: i32>(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
        if R == 0 {
            veorq_u64(a, b)
        } else {
            vxarq_u64::<R>(a, b)
        }
    }

    #[inline(always)]
    const fn pi_v(s: [[uint64x2_t; 5]; 5]) -> [[uint64x2_t; 5]; 5] {
        [
            [s[0][0], s[1][1], s[2][2], s[3][3], s[4][4]],
            [s[0][3], s[1][4], s[2][0], s[3][1], s[4][2]],
            [s[0][1], s[1][2], s[2][3], s[3][4], s[4][0]],
            [s[0][4], s[1][0], s[2][1], s[3][2], s[4][3]],
            [s[0][2], s[1][3], s[2][4], s[3][0], s[4][1]],
        ]
    }

    #[inline(always)]
    const fn pi_s(s: [[u64; 5]; 5]) -> [[u64; 5]; 5] {
        [
            [s[0][0], s[1][1], s[2][2], s[3][3], s[4][4]],
            [s[0][3], s[1][4], s[2][0], s[3][1], s[4][2]],
            [s[0][1], s[1][2], s[2][3], s[3][4], s[4][0]],
            [s[0][4], s[1][0], s[2][1], s[3][2], s[4][3]],
            [s[0][2], s[1][3], s[2][4], s[3][0], s[4][1]],
        ]
    }

    #[target_feature(enable = "sha3")]
    #[inline]
    unsafe fn chi_iota_v(s: &[[uint64x2_t; 5]; 5], rc: uint64x2_t) -> [[uint64x2_t; 5]; 5] {
        let mut out = [
            [
                vbcaxq_u64(s[0][0], s[0][2], s[0][1]),
                vbcaxq_u64(s[0][1], s[0][3], s[0][2]),
                vbcaxq_u64(s[0][2], s[0][4], s[0][3]),
                vbcaxq_u64(s[0][3], s[0][0], s[0][4]),
                vbcaxq_u64(s[0][4], s[0][1], s[0][0]),
            ],
            [
                vbcaxq_u64(s[1][0], s[1][2], s[1][1]),
                vbcaxq_u64(s[1][1], s[1][3], s[1][2]),
                vbcaxq_u64(s[1][2], s[1][4], s[1][3]),
                vbcaxq_u64(s[1][3], s[1][0], s[1][4]),
                vbcaxq_u64(s[1][4], s[1][1], s[1][0]),
            ],
            [
                vbcaxq_u64(s[2][0], s[2][2], s[2][1]),
                vbcaxq_u64(s[2][1], s[2][3], s[2][2]),
                vbcaxq_u64(s[2][2], s[2][4], s[2][3]),
                vbcaxq_u64(s[2][3], s[2][0], s[2][4]),
                vbcaxq_u64(s[2][4], s[2][1], s[2][0]),
            ],
            [
                vbcaxq_u64(s[3][0], s[3][2], s[3][1]),
                vbcaxq_u64(s[3][1], s[3][3], s[3][2]),
                vbcaxq_u64(s[3][2], s[3][4], s[3][3]),
                vbcaxq_u64(s[3][3], s[3][0], s[3][4]),
                vbcaxq_u64(s[3][4], s[3][1], s[3][0]),
            ],
            [
                vbcaxq_u64(s[4][0], s[4][2], s[4][1]),
                vbcaxq_u64(s[4][1], s[4][3], s[4][2]),
                vbcaxq_u64(s[4][2], s[4][4], s[4][3]),
                vbcaxq_u64(s[4][3], s[4][0], s[4][4]),
                vbcaxq_u64(s[4][4], s[4][1], s[4][0]),
            ],
        ];
        out[0][0] = veorq_u64(out[0][0], rc);
        out
    }

    #[inline(always)]
    fn chi_iota_s_in_place(s: &mut [[u64; 5]; 5], rc: u64) {
        for r in s.iter_mut() {
            let [a0, a1, a2, a3, a4] = *r;
            r[0] = a0 ^ (!a1 & a2);
            r[1] = a1 ^ (!a2 & a3);
            r[2] = a2 ^ (!a3 & a4);
            r[3] = a3 ^ (!a4 & a0);
            r[4] = a4 ^ (!a0 & a1);
        }
        s[0][0] ^= rc;
    }

    #[target_feature(enable = "sha3")]
    #[inline]
    unsafe fn round_v(s: &[[uint64x2_t; 5]; 5], rc: uint64x2_t) -> [[uint64x2_t; 5]; 5] {
        let p0 = veor3q_u64(veor3q_u64(s[0][0], s[1][0], s[2][0]), s[3][0], s[4][0]);
        let p1 = veor3q_u64(veor3q_u64(s[0][1], s[1][1], s[2][1]), s[3][1], s[4][1]);
        let p2 = veor3q_u64(veor3q_u64(s[0][2], s[1][2], s[2][2]), s[3][2], s[4][2]);
        let p3 = veor3q_u64(veor3q_u64(s[0][3], s[1][3], s[2][3]), s[3][3], s[4][3]);
        let p4 = veor3q_u64(veor3q_u64(s[0][4], s[1][4], s[2][4]), s[3][4], s[4][4]);
        let d0 = vrax1q_u64(p4, p1);
        let d1 = vrax1q_u64(p0, p2);
        let d2 = vrax1q_u64(p1, p3);
        let d3 = vrax1q_u64(p2, p4);
        let d4 = vrax1q_u64(p3, p0);
        let b = [
            [
                veorq_u64(s[0][0], d0),
                vxarq_u64::<{ RHO_RIGHT[1] }>(s[0][1], d1),
                vxarq_u64::<{ RHO_RIGHT[2] }>(s[0][2], d2),
                vxarq_u64::<{ RHO_RIGHT[3] }>(s[0][3], d3),
                vxarq_u64::<{ RHO_RIGHT[4] }>(s[0][4], d4),
            ],
            [
                vxarq_u64::<{ RHO_RIGHT[5] }>(s[1][0], d0),
                vxarq_u64::<{ RHO_RIGHT[6] }>(s[1][1], d1),
                vxarq_u64::<{ RHO_RIGHT[7] }>(s[1][2], d2),
                vxarq_u64::<{ RHO_RIGHT[8] }>(s[1][3], d3),
                vxarq_u64::<{ RHO_RIGHT[9] }>(s[1][4], d4),
            ],
            [
                vxarq_u64::<{ RHO_RIGHT[10] }>(s[2][0], d0),
                vxarq_u64::<{ RHO_RIGHT[11] }>(s[2][1], d1),
                vxarq_u64::<{ RHO_RIGHT[12] }>(s[2][2], d2),
                vxarq_u64::<{ RHO_RIGHT[13] }>(s[2][3], d3),
                vxarq_u64::<{ RHO_RIGHT[14] }>(s[2][4], d4),
            ],
            [
                vxarq_u64::<{ RHO_RIGHT[15] }>(s[3][0], d0),
                vxarq_u64::<{ RHO_RIGHT[16] }>(s[3][1], d1),
                vxarq_u64::<{ RHO_RIGHT[17] }>(s[3][2], d2),
                vxarq_u64::<{ RHO_RIGHT[18] }>(s[3][3], d3),
                vxarq_u64::<{ RHO_RIGHT[19] }>(s[3][4], d4),
            ],
            [
                vxarq_u64::<{ RHO_RIGHT[20] }>(s[4][0], d0),
                vxarq_u64::<{ RHO_RIGHT[21] }>(s[4][1], d1),
                vxarq_u64::<{ RHO_RIGHT[22] }>(s[4][2], d2),
                vxarq_u64::<{ RHO_RIGHT[23] }>(s[4][3], d3),
                vxarq_u64::<{ RHO_RIGHT[24] }>(s[4][4], d4),
            ],
        ];
        chi_iota_v(&pi_v(b), rc)
    }

    #[inline(always)]
    fn round_s(s: [[u64; 5]; 5], rc: u64) -> [[u64; 5]; 5] {
        let p0 = s[0][0] ^ s[1][0] ^ s[2][0] ^ s[3][0] ^ s[4][0];
        let p1 = s[0][1] ^ s[1][1] ^ s[2][1] ^ s[3][1] ^ s[4][1];
        let p2 = s[0][2] ^ s[1][2] ^ s[2][2] ^ s[3][2] ^ s[4][2];
        let p3 = s[0][3] ^ s[1][3] ^ s[2][3] ^ s[3][3] ^ s[4][3];
        let p4 = s[0][4] ^ s[1][4] ^ s[2][4] ^ s[3][4] ^ s[4][4];
        let d = [
            p4 ^ p1.rotate_left(1),
            p0 ^ p2.rotate_left(1),
            p1 ^ p3.rotate_left(1),
            p2 ^ p4.rotate_left(1),
            p3 ^ p0.rotate_left(1),
        ];
        let b = [
            [
                s[0][0] ^ d[0],
                (s[0][1] ^ d[1]).rotate_right(RHO_RIGHT[1] as u32),
                (s[0][2] ^ d[2]).rotate_right(RHO_RIGHT[2] as u32),
                (s[0][3] ^ d[3]).rotate_right(RHO_RIGHT[3] as u32),
                (s[0][4] ^ d[4]).rotate_right(RHO_RIGHT[4] as u32),
            ],
            [
                (s[1][0] ^ d[0]).rotate_right(RHO_RIGHT[5] as u32),
                (s[1][1] ^ d[1]).rotate_right(RHO_RIGHT[6] as u32),
                (s[1][2] ^ d[2]).rotate_right(RHO_RIGHT[7] as u32),
                (s[1][3] ^ d[3]).rotate_right(RHO_RIGHT[8] as u32),
                (s[1][4] ^ d[4]).rotate_right(RHO_RIGHT[9] as u32),
            ],
            [
                (s[2][0] ^ d[0]).rotate_right(RHO_RIGHT[10] as u32),
                (s[2][1] ^ d[1]).rotate_right(RHO_RIGHT[11] as u32),
                (s[2][2] ^ d[2]).rotate_right(RHO_RIGHT[12] as u32),
                (s[2][3] ^ d[3]).rotate_right(RHO_RIGHT[13] as u32),
                (s[2][4] ^ d[4]).rotate_right(RHO_RIGHT[14] as u32),
            ],
            [
                (s[3][0] ^ d[0]).rotate_right(RHO_RIGHT[15] as u32),
                (s[3][1] ^ d[1]).rotate_right(RHO_RIGHT[16] as u32),
                (s[3][2] ^ d[2]).rotate_right(RHO_RIGHT[17] as u32),
                (s[3][3] ^ d[3]).rotate_right(RHO_RIGHT[18] as u32),
                (s[3][4] ^ d[4]).rotate_right(RHO_RIGHT[19] as u32),
            ],
            [
                (s[4][0] ^ d[0]).rotate_right(RHO_RIGHT[20] as u32),
                (s[4][1] ^ d[1]).rotate_right(RHO_RIGHT[21] as u32),
                (s[4][2] ^ d[2]).rotate_right(RHO_RIGHT[22] as u32),
                (s[4][3] ^ d[3]).rotate_right(RHO_RIGHT[23] as u32),
                (s[4][4] ^ d[4]).rotate_right(RHO_RIGHT[24] as u32),
            ],
        ];
        let mut out = pi_s(b);
        chi_iota_s_in_place(&mut out, rc);
        out
    }

    #[target_feature(enable = "sha3")]
    #[inline]
    unsafe fn round23_word_v(s: &[[uint64x2_t; 5]; 5]) -> uint64x2_t {
        let p0 = veor3q_u64(veor3q_u64(s[0][0], s[1][0], s[2][0]), s[3][0], s[4][0]);
        let p1 = veor3q_u64(veor3q_u64(s[0][1], s[1][1], s[2][1]), s[3][1], s[4][1]);
        let p2 = veor3q_u64(veor3q_u64(s[0][2], s[1][2], s[2][2]), s[3][2], s[4][2]);
        let p3 = veor3q_u64(veor3q_u64(s[0][3], s[1][3], s[2][3]), s[3][3], s[4][3]);
        let p4 = veor3q_u64(veor3q_u64(s[0][4], s[1][4], s[2][4]), s[3][4], s[4][4]);
        let d0 = vrax1q_u64(p4, p1);
        let d1 = vrax1q_u64(p0, p2);
        let d2 = vrax1q_u64(p1, p3);
        let b00 = veorq_u64(s[0][0], d0);
        let b11 = vxarq_u64::<{ RHO_RIGHT[6] }>(s[1][1], d1);
        let b22 = vxarq_u64::<{ RHO_RIGHT[12] }>(s[2][2], d2);
        veorq_u64(vbcaxq_u64(b00, b22, b11), vdupq_n_u64(RC_U64[23]))
    }

    #[inline(always)]
    fn round23_word_s(s: [[u64; 5]; 5]) -> u64 {
        let p0 = s[0][0] ^ s[1][0] ^ s[2][0] ^ s[3][0] ^ s[4][0];
        let p1 = s[0][1] ^ s[1][1] ^ s[2][1] ^ s[3][1] ^ s[4][1];
        let p2 = s[0][2] ^ s[1][2] ^ s[2][2] ^ s[3][2] ^ s[4][2];
        let p3 = s[0][3] ^ s[1][3] ^ s[2][3] ^ s[3][3] ^ s[4][3];
        let p4 = s[0][4] ^ s[1][4] ^ s[2][4] ^ s[3][4] ^ s[4][4];
        let d0 = p4 ^ p1.rotate_left(1);
        let d1 = p0 ^ p2.rotate_left(1);
        let d2 = p1 ^ p3.rotate_left(1);
        let b00 = s[0][0] ^ d0;
        let b11 = (s[1][1] ^ d1).rotate_right(RHO_RIGHT[6] as u32);
        let b22 = (s[2][2] ^ d2).rotate_right(RHO_RIGHT[12] as u32);
        b00 ^ (!b11 & b22) ^ RC_U64[23]
    }

    #[target_feature(enable = "sha3")]
    #[inline]
    unsafe fn round0_v(
        pre: &[[uint64x2_t; 5]; 5],
        nonce_idx: usize,
        nonce: uint64x2_t,
        zero: uint64x2_t,
    ) -> [[uint64x2_t; 5]; 5] {
        let rot = vrax1q_u64(zero, nonce);
        let mut b = *pre;
        macro_rules! apply {
            ($nx:expr, $ny:expr) => {{
                const XP: usize = ($nx + 1) % 5;
                const XM: usize = ($nx + 4) % 5;
                b[0][XP] = xar::<{ RHO_RIGHT[XP] }>(pre[0][XP], nonce);
                b[1][XP] = xar::<{ RHO_RIGHT[5 + XP] }>(pre[1][XP], nonce);
                b[2][XP] = xar::<{ RHO_RIGHT[10 + XP] }>(pre[2][XP], nonce);
                b[3][XP] = xar::<{ RHO_RIGHT[15 + XP] }>(pre[3][XP], nonce);
                b[4][XP] = xar::<{ RHO_RIGHT[20 + XP] }>(pre[4][XP], nonce);
                b[0][XM] = xar::<{ RHO_RIGHT[XM] }>(pre[0][XM], rot);
                b[1][XM] = xar::<{ RHO_RIGHT[5 + XM] }>(pre[1][XM], rot);
                b[2][XM] = xar::<{ RHO_RIGHT[10 + XM] }>(pre[2][XM], rot);
                b[3][XM] = xar::<{ RHO_RIGHT[15 + XM] }>(pre[3][XM], rot);
                b[4][XM] = xar::<{ RHO_RIGHT[20 + XM] }>(pre[4][XM], rot);
                b[$ny][$nx] = xar::<{ RHO_RIGHT[5 * $ny + $nx] }>(pre[$ny][$nx], nonce);
            }};
        }
        match nonce_idx {
            0 => apply!(0, 0),
            1 => apply!(1, 0),
            2 => apply!(2, 0),
            3 => apply!(3, 0),
            4 => apply!(4, 0),
            5 => apply!(0, 1),
            6 => apply!(1, 1),
            7 => apply!(2, 1),
            8 => apply!(3, 1),
            9 => apply!(4, 1),
            10 => apply!(0, 2),
            11 => apply!(1, 2),
            12 => apply!(2, 2),
            13 => apply!(3, 2),
            14 => apply!(4, 2),
            _ => apply!(0, 3),
        }
        chi_iota_v(&pi_v(b), vdupq_n_u64(RC_U64[0]))
    }

    #[inline(always)]
    fn round0_s(pre: &Precomputed, nonce: u64) -> [[u64; 5]; 5] {
        let rot = nonce.rotate_left(1);
        let mut b = pre.r0_pre;
        let xp = (pre.nx + 1) % 5;
        let xm = (pre.nx + 4) % 5;
        for y in 0..5 {
            b[y][xp] = (pre.r0_pre[y][xp] ^ nonce).rotate_right(RHO_RIGHT[5 * y + xp] as u32);
            b[y][xm] = (pre.r0_pre[y][xm] ^ rot).rotate_right(RHO_RIGHT[5 * y + xm] as u32);
        }
        let nidx = 5 * pre.ny + pre.nx;
        b[pre.ny][pre.nx] =
            (pre.r0_pre[pre.ny][pre.nx] ^ nonce).rotate_right(RHO_RIGHT[nidx] as u32);
        let mut out = pi_s(b);
        chi_iota_s_in_place(&mut out, RC_U64[0]);
        out
    }

    #[cfg(feature = "test-utils")]
    #[target_feature(enable = "sha3")]
    #[inline]
    unsafe fn trace_pair(
        pow: &PreparedPow,
        nonce_idx: usize,
        n: u64,
        before_last: &[[uint64x2_t; 5]; 5],
        fast_word: uint64x2_t,
    ) {
        let full = round_v(before_last, vdupq_n_u64(RC_U64[23]));
        let mut out0 = [0u64; 25];
        let mut out1 = [0u64; 25];
        for (y, row) in full.iter().enumerate() {
            for (x, &lane) in row.iter().enumerate() {
                out0[5 * y + x] = vgetq_lane_u64::<0>(lane);
                out1[5 * y + x] = vgetq_lane_u64::<1>(lane);
            }
        }
        assert_eq!(vgetq_lane_u64::<0>(fast_word), out0[0]);
        assert_eq!(vgetq_lane_u64::<1>(fast_word), out1[0]);
        let mut in0 = *pow.lanes();
        in0[nonce_idx] = n;
        pow.trace_candidate(in0, out0);
        let mut in1 = *pow.lanes();
        in1[nonce_idx] = n.saturating_add(1);
        pow.trace_candidate(in1, out1);
    }

    #[cfg(feature = "test-utils")]
    #[inline]
    fn trace_scalar(
        pow: &PreparedPow,
        nonce_idx: usize,
        n: u64,
        before_last: [[u64; 5]; 5],
        fast_word: u64,
    ) {
        let full = round_s(before_last, RC_U64[23]);
        let mut out = [0u64; 25];
        for (y, row) in full.iter().enumerate() {
            for (x, &word) in row.iter().enumerate() {
                out[5 * y + x] = word;
            }
        }
        assert_eq!(fast_word, out[0]);
        let mut input = *pow.lanes();
        input[nonce_idx] = n;
        pow.trace_candidate(input, out);
    }

    #[target_feature(enable = "sha3")]
    pub(super) unsafe fn search_range(
        pow: &PreparedPow,
        pre: &Precomputed,
        start: u64,
        mut end: u64,
        mask: u64,
        best: &AtomicU64,
    ) -> Option<u64> {
        #[cfg(not(feature = "test-utils"))]
        let _ = pow;
        let pre_v = pre.r0_pre.map(|row| row.map(|word| vdupq_n_u64(word)));
        let nonce_idx = 5 * pre.ny + pre.nx;
        let zero = vdupq_n_u64(0);
        let step2 = vdupq_n_u64(2);
        let step3 = vdupq_n_u64(3);
        let init_pair = [start, start + 1];
        let mut nv = vld1q_u64(init_pair.as_ptr());
        let mut n = start;
        let mut next_check = start.saturating_add(CHECK_STRIDE);
        // Run 2 sequential 2-way NEON/SHA3 pairs (`4` nonces) alongside 1 scalar
        // permutation split 12 + 12 rounds (`5` nonces/iter), matching the ~2:1
        // NEON-to-scalar throughput ratio on Apple Silicon.
        while n + 5 <= end {
            if n >= next_check {
                end = end.min(best.load(Ordering::Relaxed));
                if n + 5 > end {
                    break;
                }
                next_check = n.saturating_add(CHECK_STRIDE);
            }
            let mut sv0 = round0_v(&pre_v, nonce_idx, nv, zero);
            let mut ss = round0_s(pre, n + 4);
            for r in 0..11 {
                let vr0 = 1 + 2 * r;
                sv0 = round_v(&sv0, vdupq_n_u64(RC_U64[vr0]));
                sv0 = round_v(&sv0, vdupq_n_u64(RC_U64[vr0 + 1]));
                ss = round_s(ss, RC_U64[1 + r]);
            }
            let wv0 = round23_word_v(&sv0);
            #[cfg(feature = "test-utils")]
            trace_pair(pow, nonce_idx, n, &sv0, wv0);
            if (vgetq_lane_u64::<0>(wv0) & mask) == 0 {
                return Some(n);
            }
            if (vgetq_lane_u64::<1>(wv0) & mask) == 0 {
                return Some(n + 1);
            }

            let nv1 = vaddq_u64(nv, step2);
            let mut sv1 = round0_v(&pre_v, nonce_idx, nv1, zero);
            for r in 0..11 {
                let vr0 = 1 + 2 * r;
                sv1 = round_v(&sv1, vdupq_n_u64(RC_U64[vr0]));
                sv1 = round_v(&sv1, vdupq_n_u64(RC_U64[vr0 + 1]));
                ss = round_s(ss, RC_U64[12 + r]);
            }
            let wv1 = round23_word_v(&sv1);
            let ws = round23_word_s(ss);
            #[cfg(feature = "test-utils")]
            {
                trace_pair(pow, nonce_idx, n + 2, &sv1, wv1);
                trace_scalar(pow, nonce_idx, n + 4, ss, ws);
            }
            if (vgetq_lane_u64::<0>(wv1) & mask) == 0 {
                return Some(n + 2);
            }
            if (vgetq_lane_u64::<1>(wv1) & mask) == 0 {
                return Some(n + 3);
            }
            if (ws & mask) == 0 {
                return Some(n + 4);
            }
            nv = vaddq_u64(nv1, step3);
            n += 5;
        }
        while n + 2 <= end {
            let mut sv = round0_v(&pre_v, nonce_idx, nv, zero);
            for &rc in &RC_U64[1..23] {
                sv = round_v(&sv, vdupq_n_u64(rc));
            }
            let wv = round23_word_v(&sv);
            #[cfg(feature = "test-utils")]
            trace_pair(pow, nonce_idx, n, &sv, wv);
            if (vgetq_lane_u64::<0>(wv) & mask) == 0 {
                return Some(n);
            }
            if (vgetq_lane_u64::<1>(wv) & mask) == 0 {
                return Some(n + 1);
            }
            nv = vaddq_u64(nv, step2);
            n += 2;
        }
        if n < end {
            let mut ss = round0_s(pre, n);
            for &rc in &RC_U64[1..23] {
                ss = round_s(ss, rc);
            }
            let ws = round23_word_s(ss);
            #[cfg(feature = "test-utils")]
            trace_scalar(pow, nonce_idx, n, ss, ws);
            if (ws & mask) == 0 {
                return Some(n);
            }
        }
        None
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "PoW parity test uses fixed difficulties"
)]
mod tests {
    use super::*;
    use binary_jolt_transcript::prepare_public_grind;
    use binary_jolt_verifier::transcript::{recorded_fixture, PreparedTranscript};

    // keep: (c) SIMD PoW search returns the exact least passing nonce as PreparedPow::search
    #[test]
    fn pow_search_matches_prepared_pow_all_rate_words() {
        let mut seen = 0u16;
        for pad in 0..16usize {
            let mut fixture = recorded_fixture(b"arch-pow-parity");
            let transcript = fixture.integer_prover_transcript();
            for i in 0..pad {
                transcript.public_message(&(i as u64).to_le_bytes());
            }
            let pow = prepare_public_grind(transcript).unwrap();
            seen |= 1u16 << pow.nonce_word_index();
            for difficulty in [1u32, 7, 13, 15] {
                let bits = GrindBits::new(difficulty).unwrap();
                let expected = pow.search(difficulty).unwrap().map(|n| n as u32);
                if difficulty == 7 {
                    let bound = bits.nonce_bound();
                    let portable = search_range_portable(
                        &pow,
                        pow.nonce_word_index(),
                        0,
                        bound,
                        (1u64 << difficulty) - 1,
                        &AtomicU64::new(bound),
                    );
                    assert_eq!(portable.map(|n| n as u32), expected);
                }
                assert_eq!(
                    search(&pow, bits),
                    GrindSearch::Answered(expected),
                    "pad={pad} bits={difficulty}"
                );
            }
        }
        assert_eq!(seen, u16::MAX);
    }

    // keep: (c) optimized PoW search records every completed candidate with valid suffixes and outputs
    #[cfg(feature = "test-utils")]
    #[test]
    fn pow_search_traces_completed_candidates_with_valid_suffixes_and_outputs() {
        use binary_jolt_transcript::trace_permutations;

        for difficulty in [7u32, 13] {
            let bits = GrindBits::new(difficulty).unwrap();
            let expected = {
                let mut ref_fixture = recorded_fixture(b"arch-pow-parity");
                let ref_pow =
                    prepare_public_grind(ref_fixture.integer_prover_transcript()).unwrap();
                ref_pow.search(difficulty).unwrap().unwrap() as u32
            };

            let (found, summary) = trace_permutations(|| {
                let mut fixture = recorded_fixture(b"arch-pow-parity");
                let pow = prepare_public_grind(fixture.integer_prover_transcript()).unwrap();
                search(&pow, bits)
            })
            .unwrap();
            assert_eq!(
                found,
                GrindSearch::Answered(Some(expected)),
                "bits={difficulty}"
            );
            assert!(
                summary.candidates > u64::from(expected),
                "bits={difficulty}: expected at least {} candidates, got {}",
                u64::from(expected) + 1,
                summary.candidates,
            );
        }

        // Also exercise the portable SIMD kernel under permutation tracing on ARM hosts.
        let difficulty = 7u32;
        let bits = GrindBits::new(difficulty).unwrap();
        let expected = {
            let mut ref_fixture = recorded_fixture(b"arch-pow-parity");
            let ref_pow = prepare_public_grind(ref_fixture.integer_prover_transcript()).unwrap();
            ref_pow.search(difficulty).unwrap().unwrap()
        };
        let mask = (1u64 << bits.get()) - 1;
        let (found, summary) = trace_permutations(|| {
            let mut fixture = recorded_fixture(b"arch-pow-parity");
            let pow = prepare_public_grind(fixture.integer_prover_transcript()).unwrap();
            let best = AtomicU64::new(bits.nonce_bound());
            search_range_portable(
                &pow,
                pow.nonce_word_index(),
                0,
                bits.nonce_bound(),
                mask,
                &best,
            )
        })
        .unwrap();
        assert_eq!(found, Some(expected));
        assert!(summary.candidates > expected);
    }
}
