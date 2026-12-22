use std::ops::Range;

use crate::keccak::{LANES, PI, RC, RHO};
#[cfg(not(target_arch = "aarch64"))]
use crate::primitives::packed::gf2_64::mul_wide;
#[cfg(not(target_arch = "aarch64"))]
use crate::witness::transpose64_rows;
use crate::witness::BLOCK_WORDS;

pub(crate) type State = [u64; LANES];

fn parities(state: &State) -> [u64; 5] {
    std::array::from_fn(|x| state[x] ^ state[x + 5] ^ state[x + 10] ^ state[x + 15] ^ state[x + 20])
}

#[inline]
pub(crate) fn pre_chi(state: &State) -> State {
    let c = parities(state);
    let d: [u64; 5] = std::array::from_fn(|x| c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1));
    let mut out = [0; LANES];
    for (lane, (&dst, &rotation)) in PI.iter().zip(&RHO).enumerate() {
        out[dst] = (state[lane] ^ d[lane % 5]).rotate_left(rotation);
    }
    out
}

fn chi(input: &State, output: &mut State) {
    for (row, out) in input
        .as_chunks::<5>()
        .0
        .iter()
        .zip(output.as_chunks_mut::<5>().0)
    {
        *out = std::array::from_fn(|x| row[x] ^ (!row[(x + 1) % 5] & row[(x + 2) % 5]));
    }
}

pub(crate) fn forward(state: &mut State, rounds: Range<usize>) {
    for &rc in &RC[rounds] {
        chi(&pre_chi(state), state);
        state[0] ^= rc;
    }
}

type SlicedLane = [[u64; BLOCK_WORDS]; 64];

#[expect(
    clippy::large_stack_arrays,
    reason = "The five parity lanes fit in the worker stack and are reused across all rows."
)]
pub(crate) fn step_back(rows: &mut [u64], round: usize, first: bool) {
    let state = rows
        .as_chunks_mut::<BLOCK_WORDS>()
        .0
        .as_chunks_mut::<64>()
        .0;
    let correction = if first {
        [[[0; BLOCK_WORDS]; 64]; 5]
    } else {
        undo_rho_pi(state);
        inverse_theta(state)
    };
    let mut iota = RC[round - 1];
    while iota != 0 {
        let bit = iota.trailing_zeros() as usize;
        for word in &mut state[0][bit] {
            *word = !*word;
        }
        iota &= iota - 1;
    }
    #[cfg(target_arch = "x86_64")]
    if x86::apply(state, &correction) {
        return;
    }
    inverse_rows(state, &correction);
}

fn inverse_rows(state: &mut [SlicedLane], correction: &[SlicedLane; 5]) {
    for row in state.as_chunks_mut::<5>().0 {
        let [lane0, lane1, lane2, lane3, lane4] = row;
        for z in 0..64 {
            #[cfg(target_arch = "aarch64")]
            #[expect(unsafe_code, reason = "NEON inverse-chi kernel on fixed 8-word rows")]
            // SAFETY: aarch64 has NEON and `BLOCK_WORDS == 8` is even.
            unsafe {
                use core::arch::aarch64::{vbicq_u64, veorq_u64, vld1q_u64, vst1q_u64};
                let inv_chi = |b0, b1, b2, b3, b4| {
                    // `b0 ^ (!b1 & (b2 ^ (!b3 & b4)))` using NEON `vbicq_u64(a, b) = a & !b`.
                    veorq_u64(b0, vbicq_u64(veorq_u64(b2, vbicq_u64(b4, b3)), b1))
                };
                for w in (0..BLOCK_WORDS).step_by(2) {
                    let b0 = veorq_u64(
                        vld1q_u64(lane0[z].as_ptr().add(w)),
                        vld1q_u64(correction[0][z].as_ptr().add(w)),
                    );
                    let b1 = veorq_u64(
                        vld1q_u64(lane1[z].as_ptr().add(w)),
                        vld1q_u64(correction[1][z].as_ptr().add(w)),
                    );
                    let b2 = veorq_u64(
                        vld1q_u64(lane2[z].as_ptr().add(w)),
                        vld1q_u64(correction[2][z].as_ptr().add(w)),
                    );
                    let b3 = veorq_u64(
                        vld1q_u64(lane3[z].as_ptr().add(w)),
                        vld1q_u64(correction[3][z].as_ptr().add(w)),
                    );
                    let b4 = veorq_u64(
                        vld1q_u64(lane4[z].as_ptr().add(w)),
                        vld1q_u64(correction[4][z].as_ptr().add(w)),
                    );
                    vst1q_u64(lane0[z].as_mut_ptr().add(w), inv_chi(b0, b1, b2, b3, b4));
                    vst1q_u64(lane1[z].as_mut_ptr().add(w), inv_chi(b1, b2, b3, b4, b0));
                    vst1q_u64(lane2[z].as_mut_ptr().add(w), inv_chi(b2, b3, b4, b0, b1));
                    vst1q_u64(lane3[z].as_mut_ptr().add(w), inv_chi(b3, b4, b0, b1, b2));
                    vst1q_u64(lane4[z].as_mut_ptr().add(w), inv_chi(b4, b0, b1, b2, b3));
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            for (w, &delta) in correction[0][z].iter().enumerate() {
                let b0 = lane0[z][w] ^ delta;
                let b1 = lane1[z][w] ^ correction[1][z][w];
                let b2 = lane2[z][w] ^ correction[2][z][w];
                let b3 = lane3[z][w] ^ correction[3][z][w];
                let b4 = lane4[z][w] ^ correction[4][z][w];
                // The five-lane fixed point after three inverse-chi iterations.
                lane0[z][w] = inverse_chi(b0, b1, b2, b3, b4);
                lane1[z][w] = inverse_chi(b1, b2, b3, b4, b0);
                lane2[z][w] = inverse_chi(b2, b3, b4, b0, b1);
                lane3[z][w] = inverse_chi(b3, b4, b0, b1, b2);
                lane4[z][w] = inverse_chi(b4, b0, b1, b2, b3);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[expect(
    unsafe_code,
    reason = "Feature-checked SIMD operations on fixed-size Keccak lanes"
)]
mod x86 {
    use super::{SlicedLane, BLOCK_WORDS};
    use core::arch::x86_64::{
        _mm256_andnot_si256, _mm256_loadu_si256, _mm256_storeu_si256, _mm256_xor_si256,
        _mm512_loadu_si512, _mm512_storeu_si512, _mm512_ternarylogic_epi64, _mm512_xor_si512,
    };

    pub(super) fn apply(state: &mut [SlicedLane], correction: &[SlicedLane; 5]) -> bool {
        if is_x86_feature_detected!("avx512f") {
            // SAFETY: the CPU supports AVX-512F.
            unsafe { avx512(state, correction) };
        } else if is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU supports AVX2.
            unsafe { avx2(state, correction) };
        } else {
            return false;
        }
        true
    }

    macro_rules! inverse_rows {
        ($state:ident, $correction:ident, $width:literal, $load:ident, $store:ident, $xor:ident, $chi:ident) => {{
            const { assert!(BLOCK_WORDS.is_multiple_of($width)) }
            for row in $state.as_chunks_mut::<5>().0 {
                for z in 0..64 {
                    for w in (0..BLOCK_WORDS).step_by($width) {
                        let b: [_; 5] = std::array::from_fn(|x| {
                            // SAFETY: w starts a complete vector in each fixed-size row.
                            unsafe {
                                $xor(
                                    $load(row[x][z].as_ptr().add(w).cast()),
                                    $load($correction[x][z].as_ptr().add(w).cast()),
                                )
                            }
                        });
                        for (x, lane) in row.iter_mut().enumerate() {
                            let inner = $chi(b[(x + 2) % 5], b[(x + 3) % 5], b[(x + 4) % 5]);
                            let value = $chi(b[x], b[(x + 1) % 5], inner);
                            // SAFETY: w starts a complete vector and all five inputs are loaded.
                            unsafe { $store(lane[z].as_mut_ptr().add(w).cast(), value) };
                        }
                    }
                }
            }
        }};
    }

    #[target_feature(enable = "avx2")]
    fn avx2(state: &mut [SlicedLane], correction: &[SlicedLane; 5]) {
        let chi = |a, b, c| _mm256_xor_si256(a, _mm256_andnot_si256(b, c));
        inverse_rows!(
            state,
            correction,
            4,
            _mm256_loadu_si256,
            _mm256_storeu_si256,
            _mm256_xor_si256,
            chi
        );
    }

    #[target_feature(enable = "avx512f")]
    fn avx512(state: &mut [SlicedLane], correction: &[SlicedLane; 5]) {
        let chi = |a, b, c| _mm512_ternarylogic_epi64::<0xd2>(a, b, c);
        inverse_rows!(
            state,
            correction,
            8,
            _mm512_loadu_si512,
            _mm512_storeu_si512,
            _mm512_xor_si512,
            chi
        );
    }

    // keep: (c) both vector widths must invert chi with the same correction as scalar.
    #[test]
    fn inverse_rows_match_scalar() {
        use crate::primitives::test_rng::Rng;
        let mut rng = Rng::new(31);
        let mut lane = || std::array::from_fn(|_| std::array::from_fn(|_| rng.next_u64()));
        let input: Vec<SlicedLane> = (0..10).map(|_| lane()).collect();
        let correction = std::array::from_fn(|_| lane());
        let mut expected = input.clone();
        super::inverse_rows(&mut expected, &correction);
        if is_x86_feature_detected!("avx2") {
            let mut actual = input.clone();
            // SAFETY: the CPU supports AVX2.
            unsafe { avx2(&mut actual, &correction) };
            assert_eq!(actual, expected);
        }
        if is_x86_feature_detected!("avx512f") {
            let mut actual = input;
            // SAFETY: the CPU supports AVX-512F.
            unsafe { avx512(&mut actual, &correction) };
            assert_eq!(actual, expected);
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn inverse_chi(b0: u64, b1: u64, b2: u64, b3: u64, b4: u64) -> u64 {
    b0 ^ (!b1 & (b2 ^ (!b3 & b4)))
}

#[expect(
    clippy::expect_used,
    reason = "Keccak pi has a fixed lane and a disjoint 24-lane cycle"
)]
fn undo_rho_pi(lanes: &mut [SlicedLane]) {
    let first = lanes[1];
    let mut destination = 1;
    loop {
        let source = PI[destination];
        let rotate = RHO[destination] as usize;
        let (dst, src) = if source == 1 {
            (&mut lanes[destination], &first)
        } else {
            let [dst, src] = lanes
                .get_disjoint_mut([destination, source])
                .expect("distinct lanes in the pi cycle");
            (dst, &*src)
        };
        let (low, high) = src.split_at(rotate);
        dst[..high.len()].copy_from_slice(high);
        dst[high.len()..].copy_from_slice(low);
        if source == 1 {
            break;
        }
        destination = source;
    }
}

fn inverse_theta(state: &[SlicedLane]) -> [SlicedLane; 5] {
    let parity: [SlicedLane; 5] = std::array::from_fn(|x| {
        let [lane0, lane1, lane2, lane3, lane4] = std::array::from_fn(|y| &state[x + 5 * y]);
        std::array::from_fn(|z| {
            std::array::from_fn(|w| {
                lane0[z][w] ^ lane1[z][w] ^ lane2[z][w] ^ lane3[z][w] ^ lane4[z][w]
            })
        })
    });
    correct_parity(parity)
}

#[cfg(not(target_arch = "aarch64"))]
fn correct_parity(mut parity: [SlicedLane; 5]) -> [SlicedLane; 5] {
    // Only the parity lanes need to be in instance order for the carryless products.
    for lane in &mut parity {
        transpose64_rows(lane);
    }
    for instance in 0..64 {
        let mut row = parity.each_mut().map(|lane| &mut lane[instance]);
        for w in 0..BLOCK_WORDS {
            let correction = theta_correction(row.each_ref().map(|word| word[w]));
            for (word, value) in row.iter_mut().zip(correction) {
                word[w] = value;
            }
        }
    }
    for lane in &mut parity {
        transpose64_rows(lane);
    }
    parity
}

// T is the parity map of theta. In characteristic two, raising T to a power
// of two just scales its column offsets and lane rotation by that power.
// T^64 and T^128 have no rotation and shift by ±1 and ±2 respectively, so
// their product is the identity. Apply T^191 and XOR the original parity
// to obtain the correction without transposing the sliced lanes.
#[cfg(target_arch = "aarch64")]
#[expect(
    clippy::large_stack_arrays,
    reason = "Two fixed 20 KiB parity buffers avoid heap allocation per block."
)]
fn correct_parity(mut parity: [SlicedLane; 5]) -> [SlicedLane; 5] {
    fn step<const D: usize>(src: &[SlicedLane; 5], dst: &mut [SlicedLane; 5]) {
        for x in 0..5 {
            let (a, b, c) = (&src[x], &src[(x + 5 - D % 5) % 5], &src[(x + D) % 5]);
            for z in 0..64 {
                for w in 0..BLOCK_WORDS {
                    dst[x][z][w] = a[z][w] ^ b[z][w] ^ c[(z + 64 - D) % 64][w];
                }
            }
        }
    }
    let mut tmp = [[[0; BLOCK_WORDS]; 64]; 5];
    let mut scratch = tmp;
    step::<1>(&parity, &mut tmp);
    step::<2>(&tmp, &mut scratch);
    step::<4>(&scratch, &mut tmp);
    step::<8>(&tmp, &mut scratch);
    step::<16>(&scratch, &mut tmp);
    step::<32>(&tmp, &mut scratch);
    for x in 0..5 {
        for z in 0..64 {
            for w in 0..BLOCK_WORDS {
                parity[x][z][w] ^=
                    scratch[x][z][w] ^ scratch[(x + 2) % 5][z][w] ^ scratch[(x + 3) % 5][z][w];
            }
        }
    }
    parity
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn theta_correction(parity: [u64; 5]) -> [u64; 5] {
    // The parity map is T(C)[x] = C[x] + C[x-1] + z C[x+1], with z a lane rotation.
    // Adjugate row x has coefficients (1+z+z², 1+z, 1+z²+z³, 1+z+z³, 1+z⁴)
    // on columns x through x+4. Its common denominator is det(T) = z + z² + z⁵.
    const INV_DET: u64 = 0x44d7_89af_135e_26bc;
    const _: () =
        assert!(INV_DET.rotate_left(1) ^ INV_DET.rotate_left(2) ^ INV_DET.rotate_left(5) == 1);
    let [p0, p1, p2, p3, p4] = parity;
    let sum = p0 ^ p1 ^ p2 ^ p3 ^ p4;
    std::array::from_fn(|x| {
        let [c0, c1, c2, c3, c4] = std::array::from_fn(|i| parity[(x + i) % 5]);
        let numerator = sum
            ^ (c0 ^ c1 ^ c3).rotate_left(1)
            ^ (c0 ^ c2).rotate_left(2)
            ^ (c2 ^ c3).rotate_left(3)
            ^ c4.rotate_left(4);
        let product = mul_wide(numerator, INV_DET);
        c0 ^ product as u64 ^ (product >> 64) as u64
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keccak::{along, iota_bit, linear, BITS, ROUNDS};
    use crate::primitives::test_rng::Rng;
    use crate::witness::{slice_block, BLOCK, BLOCK_LEN};

    // keep: (c) both reverse segments recover every forward pre-chi state.
    #[test]
    fn both_segments_recover_forward_pre_chi_states() {
        let mut rng = Rng::new(17);
        let inputs: Vec<State> = (0..BLOCK)
            .map(|_| std::array::from_fn(|_| rng.next_u64()))
            .collect();
        let mut middle = Vec::new();
        let mut ends = Vec::new();
        let forward: Vec<_> = inputs
            .iter()
            .map(|&input| {
                let mut state = input;
                std::array::from_fn::<_, ROUNDS, _>(|index| {
                    let bits: [bool; BITS] =
                        std::array::from_fn(|j| state[j / 64] >> (j % 64) & 1 == 1);
                    let mut pre_chi = [false; BITS];
                    linear(&bits, &mut pre_chi, |a, b| a ^ b);
                    let mut pre = [0; LANES];
                    state = [0; LANES];
                    for (j, &bit) in pre_chi.iter().enumerate() {
                        pre[j / 64] |= u64::from(bit) << (j % 64);
                        let out = bit
                            ^ (!pre_chi[along(j, 1)] & pre_chi[along(j, 2)])
                            ^ (j < 64 && iota_bit(index + 1, j));
                        state[j / 64] |= u64::from(out) << (j % 64);
                    }
                    if index == 11 {
                        middle.push(state);
                    }
                    if index == 23 {
                        ends.push(state);
                    }
                    pre
                })
            })
            .collect();
        let (mut block, mut expected) = (vec![0; BLOCK_LEN], vec![0; BLOCK_LEN]);
        for (end, rounds, start) in [(&middle, 1..=12, &inputs), (&ends, 13..=24, &middle)] {
            slice_block(&mut block, |i, lane| end[i][lane]);
            for (step, round) in rounds.rev().enumerate() {
                step_back(&mut block, round, step == 0);
                slice_block(&mut expected, |i, lane| forward[i][round - 1][lane]);
                assert_eq!(block, expected, "round {round}");
            }
            let lanes = block
                .as_chunks_mut::<BLOCK_WORDS>()
                .0
                .as_chunks_mut::<64>()
                .0;
            undo_rho_pi(lanes);
            let parity = inverse_theta(lanes);
            for (lane, rows) in lanes.iter_mut().enumerate() {
                for (row, correction) in rows.iter_mut().zip(&parity[lane % 5]) {
                    for (word, correction) in row.iter_mut().zip(correction) {
                        *word ^= correction;
                    }
                }
            }
            slice_block(&mut expected, |i, lane| start[i][lane]);
            assert_eq!(block, expected);
        }
    }
}
