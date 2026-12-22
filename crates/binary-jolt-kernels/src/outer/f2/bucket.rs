//! Early row-round (`k = 0, 1, 2`) L1D byte/nibble bucket accumulation for
//! regular cycles (`C = A & B`).
//!
//! Each round decomposes the regular-cycle residual `A(r, X) B(r, X) + C(r, X)`
//! into bit-masks over the `64 >> (k + 1)` unbound row pairs directly from the
//! raw words `A, B` (preserving `A & B != fold(A) * fold(B)`). Cycle weights
//! `lo[offset]` accumulate into L1D byte or nibble buckets with zero `F128`
//! multiplications in the inner loop, then bit-marginalize by XOR and contract
//! against `hi[block]` and `rho` once per block/chunk.

use super::{merge, OuterError, Sums, ONE, ZERO};
use crate::packed::lift::LiftError;
use crate::par::CycleChunks;
#[cfg(test)]
use crate::round::eq::eq_table;
use jolt_field::{Accumulator, F128Accumulator, F128};
use rayon::prelude::*;

#[inline(always)]
fn compact_even_bits(mut x: u64) -> u32 {
    x &= 0x5555_5555_5555_5555;
    x = (x | (x >> 1)) & 0x3333_3333_3333_3333;
    x = (x | (x >> 2)) & 0x0f0f_0f0f_0f0f_0f0f;
    x = (x | (x >> 4)) & 0x00ff_00ff_00ff_00ff;
    x = (x | (x >> 8)) & 0x0000_ffff_0000_ffff;
    (x | (x >> 16)) as u32
}

#[inline(always)]
fn compact_every_4(mut x: u64) -> u16 {
    x &= 0x1111_1111_1111_1111;
    x = (x | (x >> 3)) & 0x0303_0303_0303_0303;
    x = (x | (x >> 6)) & 0x000f_000f_000f_000f;
    x = (x | (x >> 12)) & 0x0000_00ff_0000_00ff;
    (x | (x >> 24)) as u16
}

#[cfg(test)]
#[inline(always)]
fn compact_every_8(x: u64) -> u8 {
    // Bit `8 * p` moves to `56 + p` via `2^(56 - 7 * p)`. Every cross-term
    // `8 * q + (56 - 7 * p)` for `0 <= q < p <= 7` is distinct and <= 55, so
    // no carry reaches bit 56.
    ((x & 0x0101_0101_0101_0101).wrapping_mul(0x0102_0408_1020_4080) >> 56) as u8
}

#[inline(always)]
fn nibble_bit_sums(b: &[F128; 16]) -> [F128; 4] {
    #[cfg(all(target_arch = "x86_64", not(feature = "binary-mul-count")))]
    if let Some(bits) = crate::simd::marginals(b) {
        return bits;
    }
    let mut t8 = [ZERO; 8];
    let mut s3 = b[8];
    for i in 1..8 {
        s3 += b[i + 8];
        t8[i] = b[i] + b[i + 8];
    }
    let s2 = t8[4] + t8[5] + t8[6] + t8[7];
    let t4_1 = t8[1] + t8[5];
    let t4_2 = t8[2] + t8[6];
    let t4_3 = t8[3] + t8[7];
    [t4_1 + t4_3, t4_2 + t4_3, s2, s3]
}

#[inline(always)]
fn byte_bit_sums(b: &[F128; 256]) -> [F128; 8] {
    #[cfg(all(target_arch = "x86_64", not(feature = "binary-mul-count")))]
    if let Some(bits) = crate::simd::marginals(b) {
        return bits;
    }
    let mut t128 = [ZERO; 128];
    let mut s7 = b[128];
    t128[0] = b[128];
    for i in 1..128 {
        s7 += b[i + 128];
        t128[i] = b[i] + b[i + 128];
    }
    let mut t64 = [ZERO; 64];
    let mut s6 = ZERO;
    for i in 0..64 {
        s6 += t128[i + 64];
        t64[i] = t128[i] + t128[i + 64];
    }
    let mut t32 = [ZERO; 32];
    let mut s5 = ZERO;
    for i in 0..32 {
        s5 += t64[i + 32];
        t32[i] = t64[i] + t64[i + 32];
    }
    let mut t16 = [ZERO; 16];
    let mut s4 = ZERO;
    for i in 0..16 {
        s4 += t32[i + 16];
        t16[i] = t32[i] + t32[i + 16];
    }
    let [s0, s1, s2, s3] = nibble_bit_sums(&t16);
    [s0, s1, s2, s3, s4, s5, s6, s7]
}

/// Consecutive pairs give the first slope products and both second-round
/// endpoint residuals. In each nibble the second slope product has coefficients
/// da₀ db₀, da₁ db₁, da₀ db₁ + da₁ db₀ in the basis e₀², e₁², e₀ e₁.
#[inline(always)]
fn pair_masks(a: u64, b: u64) -> [[u8; 5]; 2] {
    let ends = compact_even_bits((a ^ (a >> 1)) & (b ^ (b >> 1))).to_le_bytes();
    let da = a ^ (a >> 2);
    let db = b ^ (b >> 2);
    let diag = da & db;
    let even = compact_every_4(diag).to_le_bytes();
    let odd = compact_every_4(diag >> 1).to_le_bytes();
    let cross = compact_every_4((da & (db >> 1)) ^ ((da >> 1) & db)).to_le_bytes();
    std::array::from_fn(|i| [ends[2 * i], ends[2 * i + 1], even[i], odd[i], cross[i]])
}

pub(super) struct SecondRow([F128; 5]);

impl SecondRow {
    pub(super) fn evaluate(&self, r: F128, at_one: bool) -> [F128; 3] {
        let [lo, hi, even, odd, cross] = self.0;
        let e = ONE + r;
        let product = e * r;
        [
            product * lo,
            e * e * even + r * r * odd + product * cross,
            if at_one { product * hi } else { ZERO },
        ]
    }
}

/// Each half of a word contributes two endpoint bytes and three slope bytes.
/// The five weighted sums suffice to evaluate round one at any first challenge.
pub(super) fn first_two(
    source: &[[u64; 3]],
    chunks: CycleChunks,
    lo: &[F128],
    hi: &[F128],
    rho: &[F128],
) -> Result<(Sums, SecondRow), OuterError> {
    if rho.len() != 32 {
        return Err(LiftError::Layout.into());
    }
    let scratch = || (lo.len() >= 1024).then(|| vec![[ZERO; 256]; 10]);
    let sums = (0..chunks.len() / chunks.chunk_len())
        .into_par_iter()
        .map_init(scratch, |scratch, chunk| {
            let mut totals = [F128Accumulator::default(); 80];
            let start = chunk * chunks.chunk_len();
            let first_block = start / chunks.block_len();
            let blocks = chunks.chunk_len() / chunks.block_len();
            if let Some(buckets) = scratch {
                for (block, &high) in hi[first_block..first_block + blocks].iter().enumerate() {
                    let first = start + block * chunks.block_len();
                    for (&low, &[a, b, _]) in lo.iter().zip(&source[first..first + lo.len()]) {
                        if a == 0 || b == 0 || a == u64::MAX || b == u64::MAX {
                            continue;
                        }
                        for (tables, masks) in buckets
                            .as_chunks_mut::<5>()
                            .0
                            .iter_mut()
                            .zip(pair_masks(a, b))
                        {
                            for (table, mask) in tables.iter_mut().zip(masks) {
                                table[usize::from(mask)] += low;
                            }
                        }
                    }
                    for (table, bits) in buckets.iter_mut().zip(totals.as_chunks_mut::<8>().0) {
                        for (bit, sum) in bits.iter_mut().zip(byte_bit_sums(table)) {
                            bit.fmadd(high, sum);
                        }
                        table.fill(ZERO);
                    }
                }
            } else {
                for (block, &high) in hi[first_block..first_block + blocks].iter().enumerate() {
                    let mut buckets = [[[ZERO; 16]; 2]; 10];
                    let first = start + block * chunks.block_len();
                    for (&low, &[a, b, _]) in lo.iter().zip(&source[first..first + lo.len()]) {
                        if a == 0 || b == 0 || a == u64::MAX || b == u64::MAX {
                            continue;
                        }
                        for (tables, mask) in buckets
                            .iter_mut()
                            .zip(pair_masks(a, b).into_iter().flatten())
                        {
                            tables[0][usize::from(mask & 15)] += low;
                            tables[1][usize::from(mask >> 4)] += low;
                        }
                    }
                    for (table, bits) in buckets.iter().flatten().zip(totals.as_chunks_mut::<4>().0)
                    {
                        for (bit, sum) in bits.iter_mut().zip(nibble_bit_sums(table)) {
                            bit.fmadd(high, sum);
                        }
                    }
                }
            }
            totals
        })
        .reduce(|| [F128Accumulator::default(); 80], merge)
        .map(Accumulator::reduce);
    let mut leading = F128Accumulator::default();
    let mut second = [F128Accumulator::default(); 5];
    for (half, weights) in sums.as_chunks::<40>().0.iter().zip(rho.as_chunks::<16>().0) {
        for (i, pair) in weights.as_chunks::<2>().0.iter().enumerate() {
            // Summing out the second row coordinate recovers its suffix equality.
            let weight = pair[0] + pair[1];
            for j in 0..2 {
                leading.fmadd(pair[j], half[2 * i + j]);
                second[j].fmadd(weight, half[2 * i + j]);
            }
            for j in 2..5 {
                second[j].fmadd(weight, half[8 * j + i]);
            }
        }
    }
    Ok((
        [ZERO, leading.reduce()],
        SecondRow(second.map(Accumulator::reduce)),
    ))
}

#[cfg(test)]
/// Row round `k = 2`: 8 eight-bit groups with 6 residual pair masks
/// `Σ_{i<j} e_i e_j ((a_i ^ a_j) & (b_i ^ b_j))` and 10 product masks
/// (4 diagonal `e_i^2`, 6 off-diagonal `e_i e_j`), accumulated in 8 KB L1D
/// nibble buckets.
pub(super) fn pass_k2<const AT_ONE: bool>(
    source: &[[u64; 3]],
    chunks: CycleChunks,
    lo: &[F128],
    hi: &[F128],
    point: &[F128],
    rho: &[F128],
) -> Result<Sums, OuterError> {
    if point.len() != 2 || rho.len() != 8 {
        return Err(LiftError::Layout.into());
    }
    let e = eq_table(point, None);
    let [e0, e1, e2, e3] = [e[0], e[1], e[2], e[3]];
    let pair_w = [e0 * e1, e0 * e2, e0 * e3, e1 * e2, e1 * e3, e2 * e3];
    let diag_w = [e0 * e0, e1 * e1, e2 * e2, e3 * e3];
    let sums = (0..chunks.len() / chunks.chunk_len())
        .into_par_iter()
        .map(|chunk| {
            let mut total_bits = [[F128Accumulator::default(); 8]; 16];
            let mut buckets = vec![[[ZERO; 16]; 2]; 16];
            let start = chunk * chunks.chunk_len();
            let first_block = start / chunks.block_len();
            let blocks = chunks.chunk_len() / chunks.block_len();
            for (block, &high) in hi[first_block..first_block + blocks].iter().enumerate() {
                for mask_buckets in &mut buckets {
                    mask_buckets[0].fill(ZERO);
                    mask_buckets[1].fill(ZERO);
                }
                let first = start + block * chunks.block_len();
                for (&low, &[a, b, _]) in lo.iter().zip(&source[first..first + lo.len()]) {
                    if a == 0 || b == 0 {
                        continue;
                    }
                    macro_rules! accum_k2 {
                        ($m:expr, $expr:expr) => {{
                            let w = $expr & 0x0101_0101_0101_0101;
                            if w != 0 {
                                let mask = (w.wrapping_mul(0x0102_0408_1020_4080) >> 56) as usize;
                                buckets[$m][0][mask & 0xf] += low;
                                buckets[$m][1][mask >> 4] += low;
                            }
                        }};
                    }
                    let (sa, sb) = if AT_ONE { (a >> 4, b >> 4) } else { (a, b) };
                    if sa != 0 && sb != 0 {
                        let (a0, a1, a2, a3) = (sa, sa >> 1, sa >> 2, sa >> 3);
                        let (b0, b1, b2, b3) = (sb, sb >> 1, sb >> 2, sb >> 3);
                        accum_k2!(0, (a0 ^ a1) & (b0 ^ b1));
                        accum_k2!(1, (a0 ^ a2) & (b0 ^ b2));
                        accum_k2!(2, (a0 ^ a3) & (b0 ^ b3));
                        accum_k2!(3, (a1 ^ a2) & (b1 ^ b2));
                        accum_k2!(4, (a1 ^ a3) & (b1 ^ b3));
                        accum_k2!(5, (a2 ^ a3) & (b2 ^ b3));
                    }
                    let da = a ^ (a >> 4);
                    let db = b ^ (b >> 4);
                    if da != 0 && db != 0 {
                        let (da0, da1, da2, da3) = (da, da >> 1, da >> 2, da >> 3);
                        let (db0, db1, db2, db3) = (db, db >> 1, db >> 2, db >> 3);
                        accum_k2!(6, da0 & db0);
                        accum_k2!(7, da1 & db1);
                        accum_k2!(8, da2 & db2);
                        accum_k2!(9, da3 & db3);
                        accum_k2!(10, (da0 & db1) ^ (da1 & db0));
                        accum_k2!(11, (da0 & db2) ^ (da2 & db0));
                        accum_k2!(12, (da0 & db3) ^ (da3 & db0));
                        accum_k2!(13, (da1 & db2) ^ (da2 & db1));
                        accum_k2!(14, (da1 & db3) ^ (da3 & db1));
                        accum_k2!(15, (da2 & db3) ^ (da3 & db2));
                    }
                }
                for (m, mask_buckets) in buckets.iter().enumerate() {
                    let lo_bits = nibble_bit_sums(&mask_buckets[0]);
                    let hi_bits = nibble_bit_sums(&mask_buckets[1]);
                    for (bit, &sum) in lo_bits.iter().enumerate() {
                        if sum != ZERO {
                            total_bits[m][bit].fmadd(high, sum);
                        }
                    }
                    for (bit, &sum) in hi_bits.iter().enumerate() {
                        if sum != ZERO {
                            total_bits[m][4 + bit].fmadd(high, sum);
                        }
                    }
                }
            }
            let contracted: [F128; 16] = std::array::from_fn(|m| {
                let mut sum = F128Accumulator::default();
                for (acc, &weight) in total_bits[m].into_iter().zip(rho) {
                    let value = acc.reduce();
                    if value != ZERO {
                        sum.fmadd(weight, value);
                    }
                }
                sum.reduce()
            });
            let mut out = [F128Accumulator::default(); 2];
            for i in 0..6 {
                out[0].fmadd(pair_w[i], contracted[i]);
                out[1].fmadd(pair_w[i], contracted[10 + i]);
            }
            for i in 0..4 {
                out[1].fmadd(diag_w[i], contracted[6 + i]);
            }
            out
        })
        .reduce(|| [F128Accumulator::default(); 2], merge);
    Ok(sums.map(Accumulator::reduce))
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "valid test fixtures")]
mod tests {
    use super::super::geometry::MonomialGeometry;
    use super::super::monomial::{JointNibble, Monomial};
    use super::{
        byte_bit_sums, compact_even_bits, compact_every_4, compact_every_8, first_two,
        nibble_bit_sums, pass_k2, ZERO,
    };
    use crate::par::CycleChunks;
    use crate::round::eq::eq_table;
    use jolt_field::F128;

    // keep: (c) bit compaction helpers match bit-by-bit extraction across all bit positions
    #[test]
    fn bit_compaction_helpers_match_reference() {
        for word in [
            0_u64,
            u64::MAX,
            0x0123_4567_89ab_cdef,
            0xfedc_ba98_7654_3210,
            0x5555_aaaa_1111_8888,
        ] {
            let mut exp2 = 0_u32;
            for i in 0..32 {
                exp2 |= (((word >> (2 * i)) & 1) as u32) << i;
            }
            assert_eq!(compact_even_bits(word), exp2);

            let mut exp4 = 0_u16;
            for i in 0..16 {
                exp4 |= (((word >> (4 * i)) & 1) as u16) << i;
            }
            assert_eq!(compact_every_4(word), exp4);

            let mut exp8 = 0_u8;
            for i in 0..8 {
                exp8 |= (((word >> (8 * i)) & 1) as u8) << i;
            }
            assert_eq!(compact_every_8(word), exp8);
        }
    }

    // keep: (c) nibble and byte bucket bit-marginalization equals direct subset XOR
    #[test]
    fn bucket_marginalization_matches_direct_sum() {
        let nibble: [F128; 16] =
            std::array::from_fn(|i| F128::from_raw((i as u128 + 1) * 0x1020_3040_5060_7081));
        let got4 = nibble_bit_sums(&nibble);
        for (bit, &val) in got4.iter().enumerate() {
            let expected: F128 = (0..16)
                .filter(|v| (v >> bit) & 1 == 1)
                .fold(ZERO, |acc, v| acc + nibble[v]);
            assert_eq!(val, expected);
        }

        let byte: [F128; 256] =
            std::array::from_fn(|i| F128::from_raw((i as u128 + 3) * 0x9e37_79b9_7f4a_7c15));
        let got8 = byte_bit_sums(&byte);
        for (bit, &val) in got8.iter().enumerate() {
            let expected: F128 = (0..256)
                .filter(|v| (v >> bit) & 1 == 1)
                .fold(ZERO, |acc, v| acc + byte[v]);
            assert_eq!(val, expected);
        }
    }

    // keep: (c) L1D bucket passes for k=0,1,2 match reference Monomial and JointNibble passes
    #[test]
    fn bucket_passes_match_monomial_reference() {
        // Test both small (nibble) and large (byte) block sizes.
        for log_t in [6, 12, 19] {
            let n = 1_usize << log_t;
            let mut state = 0x1234_5678_9abc_def0_u64;
            let mut next = || {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                state
            };
            let source: Vec<[u64; 3]> = (0..n)
                .map(|i| {
                    if i % 5 == 0 {
                        [0; 3]
                    } else if i % 7 == 0 {
                        let b = next();
                        [u64::MAX, b, b]
                    } else if i % 11 == 0 {
                        let a = next() & 0xffff_ffff;
                        let b = next() & 0xffff_ffff;
                        [a, b, a & b]
                    } else {
                        let a = next();
                        let b = next();
                        [a, b, a & b]
                    }
                })
                .collect();
            let chunks = CycleChunks::new(log_t, 0).unwrap();
            let tau: Vec<F128> = (0..6 + log_t)
                .map(|i| F128::from_raw((i as u128 + 7) * 0x1_0001_0003))
                .collect();
            let (lo_pt, hi_pt) = chunks.split_point(&tau[6..]).unwrap();
            let (lo, hi) = (eq_table(lo_pt, None), eq_table(hi_pt, None));

            let rho0 = eq_table(&tau[1..6], None);
            const G0: MonomialGeometry = MonomialGeometry::new(0);
            let ref0 = Monomial::new(&[], &rho0)
                .unwrap()
                .pass::<0, false, { G0.n }, { G0.tables }, { G0.count }, { G0.squared }>(
                    &source, chunks, &lo, &hi,
                )
                .unwrap();
            let (first, second) = first_two(&source, chunks, &lo, &hi, &rho0).unwrap();
            assert_eq!(first, ref0);

            let p1 = [F128::from_raw(0xdead_beef_cafe_0001)];
            let rho1 = eq_table(&tau[2..6], None);
            const G1: MonomialGeometry = MonomialGeometry::new(1);
            let m1 = Monomial::new(&p1, &rho1).unwrap();
            let ref1_0 = m1
                .pass::<1, false, { G1.n }, { G1.tables }, { G1.count }, { G1.squared }>(
                    &source, chunks, &lo, &hi,
                )
                .unwrap();
            let ref1_1 = m1
                .pass::<1, true, { G1.n }, { G1.tables }, { G1.count }, { G1.squared }>(
                    &source, chunks, &lo, &hi,
                )
                .unwrap();
            let [zero, leading, unused] = second.evaluate(p1[0], false);
            assert_eq!([zero, leading], ref1_0);
            assert_eq!(unused, ZERO);
            let [_, leading, one] = second.evaluate(p1[0], true);
            assert_eq!([one, leading], ref1_1);

            let p2 = [
                F128::from_raw(0xdead_beef_cafe_0001),
                F128::from_raw(0x1357_9bdf_2468_ace1),
            ];
            let rho2 = eq_table(&tau[3..6], None);
            const G2: MonomialGeometry = MonomialGeometry::new(2);
            let ref2_0 = JointNibble::new(&p2, &rho2)
                .unwrap()
                .pass::<false>(&source, chunks, &lo, &hi);
            let ref2_1 = Monomial::new(&p2, &rho2)
                .unwrap()
                .pass::<2, true, { G2.n }, { G2.tables }, { G2.count }, { G2.squared }>(
                    &source, chunks, &lo, &hi,
                )
                .unwrap();
            let j2_1 = JointNibble::new(&p2, &rho2)
                .unwrap()
                .pass::<true>(&source, chunks, &lo, &hi);
            assert_eq!(j2_1, ref2_1);
            assert_eq!(
                pass_k2::<false>(&source, chunks, &lo, &hi, &p2, &rho2).unwrap(),
                ref2_0
            );
            assert_eq!(
                pass_k2::<true>(&source, chunks, &lo, &hi, &p2, &rho2).unwrap(),
                ref2_1
            );
        }
    }
}
