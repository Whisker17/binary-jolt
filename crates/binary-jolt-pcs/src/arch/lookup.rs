//! SIMD 16-byte (128 KiB L2-resident) linear-block evaluators for `PhiTables::evaluate`
//! and precomputed `F128` scalar factors for bridge-weight evaluation.

#[cfg(target_arch = "x86_64")]
pub(crate) use super::x86::PreparedFactor;

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_feature = "aes",
    target_endian = "little"
))]
use jolt_field::F128;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl")]
#[inline]
unsafe fn phi_lookup_avx512(tables: &[[[u64; 4]; 256]; 16], bytes: [u8; 16]) -> [u64; 4] {
    use core::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm256_setzero_si256, _mm256_storeu_si256,
        _mm256_ternarylogic_epi64,
    };
    let mut acc = _mm256_setzero_si256();
    for i in 0..8 {
        let lo: __m256i =
            _mm256_loadu_si256(tables[2 * i][usize::from(bytes[2 * i])].as_ptr().cast());
        let hi: __m256i = _mm256_loadu_si256(
            tables[2 * i + 1][usize::from(bytes[2 * i + 1])]
                .as_ptr()
                .cast(),
        );
        acc = _mm256_ternarylogic_epi64::<0x96>(acc, lo, hi);
    }
    let mut output = [0u64; 4];
    _mm256_storeu_si256(output.as_mut_ptr().cast(), acc);
    output
}

#[cfg(all(
    target_arch = "x86_64",
    not(all(target_feature = "avx512f", target_feature = "avx512vl"))
))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn phi_lookup_avx2(tables: &[[[u64; 4]; 256]; 16], bytes: [u8; 16]) -> [u64; 4] {
    use core::arch::x86_64::{
        _mm256_loadu_si256, _mm256_setzero_si256, _mm256_storeu_si256, _mm256_xor_si256,
    };
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    for i in 0..8 {
        let lo = _mm256_loadu_si256(tables[2 * i][usize::from(bytes[2 * i])].as_ptr().cast());
        let hi = _mm256_loadu_si256(
            tables[2 * i + 1][usize::from(bytes[2 * i + 1])]
                .as_ptr()
                .cast(),
        );
        acc0 = _mm256_xor_si256(acc0, lo);
        acc1 = _mm256_xor_si256(acc1, hi);
    }
    let mut output = [0u64; 4];
    _mm256_storeu_si256(output.as_mut_ptr().cast(), _mm256_xor_si256(acc0, acc1));
    output
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn phi_lookup(tables: &[[[u64; 4]; 256]; 16], bytes: [u8; 16]) -> [u64; 4] {
    #[cfg(all(target_feature = "avx512f", target_feature = "avx512vl"))]
    // SAFETY: AVX-512F and AVX-512VL are statically enabled.
    return unsafe { phi_lookup_avx512(tables, bytes) };

    #[cfg(not(all(target_feature = "avx512f", target_feature = "avx512vl")))]
    {
        if super::x86::avx512() && std::arch::is_x86_feature_detected!("avx512vl") {
            // SAFETY: runtime CPUID confirmed AVX-512F and AVX-512VL.
            return unsafe { phi_lookup_avx512(tables, bytes) };
        }
        #[cfg(target_feature = "avx2")]
        // SAFETY: AVX2 is statically enabled.
        return unsafe { phi_lookup_avx2(tables, bytes) };

        #[cfg(not(target_feature = "avx2"))]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: runtime CPUID confirmed AVX2.
                return unsafe { phi_lookup_avx2(tables, bytes) };
            }
            phi_lookup_scalar(tables, bytes)
        }
    }
}

#[cfg(all(
    target_arch = "x86_64",
    not(target_feature = "avx2"),
    not(all(target_feature = "avx512f", target_feature = "avx512vl"))
))]
#[inline]
fn phi_lookup_scalar(tables: &[[[u64; 4]; 256]; 16], bytes: [u8; 16]) -> [u64; 4] {
    let mut sum = [0u64; 4];
    for (i, byte) in bytes.into_iter().enumerate() {
        let entry = tables[i][usize::from(byte)];
        for j in 0..4 {
            sum[j] ^= entry[j];
        }
    }
    sum
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[target_feature(enable = "sha3")]
#[inline]
unsafe fn phi_lookup_neon_sha3(tables: &[[[u64; 4]; 256]; 16], bytes: [u8; 16]) -> [u64; 4] {
    use core::arch::aarch64::{vdupq_n_u64, veor3q_u64, veorq_u64, vld1q_u64, vst1q_u64};
    let mut a0 = vdupq_n_u64(0);
    let mut a1 = vdupq_n_u64(0);
    let mut b0 = vdupq_n_u64(0);
    let mut b1 = vdupq_n_u64(0);
    for i in 0..4 {
        let p0 = tables[4 * i][usize::from(bytes[4 * i])].as_ptr();
        let p1 = tables[4 * i + 1][usize::from(bytes[4 * i + 1])].as_ptr();
        let p2 = tables[4 * i + 2][usize::from(bytes[4 * i + 2])].as_ptr();
        let p3 = tables[4 * i + 3][usize::from(bytes[4 * i + 3])].as_ptr();
        a0 = veor3q_u64(a0, vld1q_u64(p0), vld1q_u64(p1));
        a1 = veor3q_u64(a1, vld1q_u64(p0.add(2)), vld1q_u64(p1.add(2)));
        b0 = veor3q_u64(b0, vld1q_u64(p2), vld1q_u64(p3));
        b1 = veor3q_u64(b1, vld1q_u64(p2.add(2)), vld1q_u64(p3.add(2)));
    }
    let mut output = [0u64; 4];
    vst1q_u64(output.as_mut_ptr(), veorq_u64(a0, b0));
    vst1q_u64(output.as_mut_ptr().add(2), veorq_u64(a1, b1));
    output
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    any(test, not(target_feature = "sha3"))
))]
#[inline]
fn phi_lookup_neon(tables: &[[[u64; 4]; 256]; 16], bytes: [u8; 16]) -> [u64; 4] {
    use core::arch::aarch64::{vdupq_n_u64, veorq_u64, vld1q_u64, vst1q_u64};
    // SAFETY: cfg enables NEON; `tables` has 16 tables of 256 `[u64; 4]` entries.
    unsafe {
        let mut a0 = vdupq_n_u64(0);
        let mut a1 = vdupq_n_u64(0);
        let mut b0 = vdupq_n_u64(0);
        let mut b1 = vdupq_n_u64(0);
        for i in 0..8 {
            let p0 = tables[2 * i][usize::from(bytes[2 * i])].as_ptr();
            let p1 = tables[2 * i + 1][usize::from(bytes[2 * i + 1])].as_ptr();
            a0 = veorq_u64(a0, vld1q_u64(p0));
            a1 = veorq_u64(a1, vld1q_u64(p0.add(2)));
            b0 = veorq_u64(b0, vld1q_u64(p1));
            b1 = veorq_u64(b1, vld1q_u64(p1.add(2)));
        }
        let mut output = [0u64; 4];
        vst1q_u64(output.as_mut_ptr(), veorq_u64(a0, b0));
        vst1q_u64(output.as_mut_ptr().add(2), veorq_u64(a1, b1));
        output
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
pub(crate) fn phi_lookup(tables: &[[[u64; 4]; 256]; 16], bytes: [u8; 16]) -> [u64; 4] {
    #[cfg(target_feature = "sha3")]
    // SAFETY: ARMv8.2-SHA3 (`veor3q_u64`) is statically enabled.
    return unsafe { phi_lookup_neon_sha3(tables, bytes) };

    #[cfg(not(target_feature = "sha3"))]
    {
        if std::arch::is_aarch64_feature_detected!("sha3") {
            // SAFETY: runtime CPUID confirmed ARMv8.2-SHA3 (`veor3q_u64`).
            return unsafe { phi_lookup_neon_sha3(tables, bytes) };
        }
        phi_lookup_neon(tables, bytes)
    }
}

/// Precomputed `F128` multiplier hoisted across a block of rows sharing one factor.
#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_feature = "aes",
    target_endian = "little"
))]
#[derive(Clone, Copy)]
pub(crate) struct PreparedFactor {
    k_lo: core::arch::aarch64::uint64x2_t,
    k_hi: core::arch::aarch64::uint64x2_t,
    k0: u64,
    k1: u64,
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_feature = "aes",
    target_endian = "little"
))]
impl PreparedFactor {
    #[inline]
    pub(crate) fn new(factor: F128) -> Self {
        use core::arch::aarch64::{
            vdupq_n_u64, veorq_u64, vextq_u64, vgetq_lane_u64, vmull_high_p64,
            vreinterpretq_p64_u64, vreinterpretq_u64_p128, vzip1q_u64, vzip2q_u64,
        };
        // SAFETY: cfg enables NEON and AES (PMULL) on little-endian aarch64.
        unsafe {
            let t = vreinterpretq_u64_p128(factor.to_raw());
            let zero = vdupq_n_u64(0);
            let mod_vec = vdupq_n_u64(0x87);
            let tail = vreinterpretq_u64_p128(vmull_high_p64(
                vreinterpretq_p64_u64(t),
                vreinterpretq_p64_u64(mod_vec),
            ));
            let u = veorq_u64(vextq_u64::<1>(zero, t), tail);
            let k_lo = vzip1q_u64(t, u);
            let k_hi = vzip2q_u64(t, u);
            Self {
                k_lo,
                k_hi,
                k0: vgetq_lane_u64::<0>(k_lo),
                k1: vgetq_lane_u64::<0>(k_hi),
            }
        }
    }

    #[inline(always)]
    pub(crate) fn mul(self, rhs: F128) -> F128 {
        self.mul_add(F128::from_raw(0), rhs)
    }

    #[inline(always)]
    pub(crate) fn mul_add(self, addend: F128, rhs: F128) -> F128 {
        #[cfg(target_feature = "sha3")]
        use core::arch::aarch64::veor3q_u64;
        use core::arch::aarch64::{
            vdupq_n_u64, veorq_u64, vextq_u64, vgetq_lane_u64, vmull_high_p64, vmull_p64,
            vreinterpretq_p128_u64, vreinterpretq_p64_u64, vreinterpretq_u64_p128,
        };
        // SAFETY: cfg enables NEON and AES (PMULL) on little-endian aarch64.
        unsafe {
            let a = vreinterpretq_u64_p128(addend.to_raw());
            let r = vreinterpretq_u64_p128(rhs.to_raw());
            let r_lo = vgetq_lane_u64::<0>(r);
            let p0 = vreinterpretq_u64_p128(vmull_p64(r_lo, self.k0));
            let p1 = vreinterpretq_u64_p128(vmull_high_p64(
                vreinterpretq_p64_u64(r),
                vreinterpretq_p64_u64(self.k_lo),
            ));
            let p2 = vreinterpretq_u64_p128(vmull_p64(r_lo, self.k1));
            let p3 = vreinterpretq_u64_p128(vmull_high_p64(
                vreinterpretq_p64_u64(r),
                vreinterpretq_p64_u64(self.k_hi),
            ));
            let zero = vdupq_n_u64(0);
            let mod_vec = vdupq_n_u64(0x87);
            let mid = veorq_u64(p2, p3);
            let tail = vreinterpretq_u64_p128(vmull_high_p64(
                vreinterpretq_p64_u64(mid),
                vreinterpretq_p64_u64(mod_vec),
            ));
            #[cfg(target_feature = "sha3")]
            let res = veor3q_u64(veor3q_u64(a, p0, p1), vextq_u64::<1>(zero, mid), tail);
            #[cfg(not(target_feature = "sha3"))]
            let res = veorq_u64(
                veorq_u64(veorq_u64(a, p0), p1),
                veorq_u64(vextq_u64::<1>(zero, mid), tail),
            );
            F128::from_raw(vreinterpretq_p128_u64(res))
        }
    }

    /// Computes `addend + f0 * r0 + f1 * r1` sharing a single tail reduction.
    #[inline(always)]
    pub(crate) fn mul_add2(addend: F128, f0: Self, r0: F128, f1: Self, r1: F128) -> F128 {
        #[cfg(target_feature = "sha3")]
        use core::arch::aarch64::veor3q_u64;
        use core::arch::aarch64::{
            vdupq_n_u64, veorq_u64, vextq_u64, vgetq_lane_u64, vmull_high_p64, vmull_p64,
            vreinterpretq_p128_u64, vreinterpretq_p64_u64, vreinterpretq_u64_p128,
        };
        // SAFETY: cfg enables NEON and AES (PMULL) on little-endian aarch64.
        unsafe {
            let a = vreinterpretq_u64_p128(addend.to_raw());
            let v0 = vreinterpretq_u64_p128(r0.to_raw());
            let v1 = vreinterpretq_u64_p128(r1.to_raw());
            let l0 = vgetq_lane_u64::<0>(v0);
            let l1 = vgetq_lane_u64::<0>(v1);
            let p0 = vreinterpretq_u64_p128(vmull_p64(l0, f0.k0));
            let p1 = vreinterpretq_u64_p128(vmull_high_p64(
                vreinterpretq_p64_u64(v0),
                vreinterpretq_p64_u64(f0.k_lo),
            ));
            let p2 = vreinterpretq_u64_p128(vmull_p64(l0, f0.k1));
            let p3 = vreinterpretq_u64_p128(vmull_high_p64(
                vreinterpretq_p64_u64(v0),
                vreinterpretq_p64_u64(f0.k_hi),
            ));
            let q0 = vreinterpretq_u64_p128(vmull_p64(l1, f1.k0));
            let q1 = vreinterpretq_u64_p128(vmull_high_p64(
                vreinterpretq_p64_u64(v1),
                vreinterpretq_p64_u64(f1.k_lo),
            ));
            let q2 = vreinterpretq_u64_p128(vmull_p64(l1, f1.k1));
            let q3 = vreinterpretq_u64_p128(vmull_high_p64(
                vreinterpretq_p64_u64(v1),
                vreinterpretq_p64_u64(f1.k_hi),
            ));
            let zero = vdupq_n_u64(0);
            let mod_vec = vdupq_n_u64(0x87);
            #[cfg(target_feature = "sha3")]
            let (low, mid) = (
                veor3q_u64(veor3q_u64(a, p0, p1), q0, q1),
                veorq_u64(veorq_u64(p2, p3), veorq_u64(q2, q3)),
            );
            #[cfg(not(target_feature = "sha3"))]
            let (low, mid) = (
                veorq_u64(veorq_u64(a, veorq_u64(p0, p1)), veorq_u64(q0, q1)),
                veorq_u64(veorq_u64(p2, p3), veorq_u64(q2, q3)),
            );
            let tail = vreinterpretq_u64_p128(vmull_high_p64(
                vreinterpretq_p64_u64(mid),
                vreinterpretq_p64_u64(mod_vec),
            ));
            #[cfg(target_feature = "sha3")]
            let res = veor3q_u64(low, vextq_u64::<1>(zero, mid), tail);
            #[cfg(not(target_feature = "sha3"))]
            let res = veorq_u64(low, veorq_u64(vextq_u64::<1>(zero, mid), tail));
            F128::from_raw(vreinterpretq_p128_u64(res))
        }
    }

    /// Computes `dst[i] += self * src[i]` for `i in 0..dst.len().min(src.len())`.
    #[inline]
    pub(crate) fn mul_add_slice(self, dst: &mut [F128], src: &[F128]) {
        #[cfg(target_feature = "sha3")]
        use core::arch::aarch64::veor3q_u64;
        use core::arch::aarch64::{
            uint64x2_t, vdupq_n_u64, veorq_u64, vextq_u64, vgetq_lane_u64, vld1q_u64,
            vmull_high_p64, vmull_p64, vreinterpretq_p64_u64, vreinterpretq_u64_p128, vst1q_u64,
        };
        let n = dst.len().min(src.len());
        let d_ptr = dst.as_mut_ptr().cast::<u64>();
        let s_ptr = src.as_ptr().cast::<u64>();
        #[inline(always)]
        unsafe fn step(
            a: uint64x2_t,
            r: uint64x2_t,
            f: PreparedFactor,
            mod_vec: uint64x2_t,
            zero: uint64x2_t,
        ) -> uint64x2_t {
            let r_lo = vgetq_lane_u64::<0>(r);
            let p0 = vreinterpretq_u64_p128(vmull_p64(r_lo, f.k0));
            let p1 = vreinterpretq_u64_p128(vmull_high_p64(
                vreinterpretq_p64_u64(r),
                vreinterpretq_p64_u64(f.k_lo),
            ));
            let p2 = vreinterpretq_u64_p128(vmull_p64(r_lo, f.k1));
            let p3 = vreinterpretq_u64_p128(vmull_high_p64(
                vreinterpretq_p64_u64(r),
                vreinterpretq_p64_u64(f.k_hi),
            ));
            let mid = veorq_u64(p2, p3);
            let tail = vreinterpretq_u64_p128(vmull_high_p64(
                vreinterpretq_p64_u64(mid),
                vreinterpretq_p64_u64(mod_vec),
            ));
            #[cfg(target_feature = "sha3")]
            {
                veor3q_u64(veor3q_u64(a, p0, p1), vextq_u64::<1>(zero, mid), tail)
            }
            #[cfg(not(target_feature = "sha3"))]
            {
                veorq_u64(
                    veorq_u64(veorq_u64(a, p0), p1),
                    veorq_u64(vextq_u64::<1>(zero, mid), tail),
                )
            }
        }
        // SAFETY: `F128` is `#[repr(transparent)]` over little-endian `u128`;
        // `dst` and `src` have length >= `n` and do not alias.
        unsafe {
            let zero = vdupq_n_u64(0);
            let mod_vec = vdupq_n_u64(0x87);
            let mut i = 0usize;
            while i + 2 <= n {
                let off = i * 2;
                let a0 = vld1q_u64(d_ptr.add(off));
                let r0 = vld1q_u64(s_ptr.add(off));
                let a1 = vld1q_u64(d_ptr.add(off + 2));
                let r1 = vld1q_u64(s_ptr.add(off + 2));
                let o0 = step(a0, r0, self, mod_vec, zero);
                let o1 = step(a1, r1, self, mod_vec, zero);
                vst1q_u64(d_ptr.add(off), o0);
                vst1q_u64(d_ptr.add(off + 2), o1);
                i += 2;
            }
            if i < n {
                let off = i * 2;
                let a = vld1q_u64(d_ptr.add(off));
                let r = vld1q_u64(s_ptr.add(off));
                let o = step(a, r, self, mod_vec, zero);
                vst1q_u64(d_ptr.add(off), o);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::phi_lookup;

    // keep: (c) SIMD 8-bit phi_lookup matches scalar XOR across all 128 basis vectors and random words
    #[test]
    fn phi_lookup_matches_scalar_all_basis_vectors() {
        let mut seed = 0x3b7a_9c12_f0e4_51d3u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let Ok(mut tables): Result<Box<[[[u64; 4]; 256]; 16]>, _> =
            vec![[[0u64; 4]; 256]; 16].into_boxed_slice().try_into()
        else {
            unreachable!()
        };
        for table in &mut *tables {
            let basis: [[u64; 4]; 8] = std::array::from_fn(|_| std::array::from_fn(|_| next()));
            for byte in 1usize..256 {
                let bit = byte.trailing_zeros() as usize;
                let prev = table[byte & (byte - 1)];
                table[byte] = std::array::from_fn(|w| prev[w] ^ basis[bit][w]);
            }
        }
        let scalar = |bytes: [u8; 16]| {
            let mut sum = [0u64; 4];
            for (i, byte) in bytes.into_iter().enumerate() {
                let entry = tables[i][usize::from(byte)];
                for w in 0..4 {
                    sum[w] ^= entry[w];
                }
            }
            sum
        };
        assert_eq!(phi_lookup(&tables, [0; 16]), [0; 4]);
        for bit in 0..128 {
            let bytes = (1u128 << bit).to_le_bytes();
            let expected = scalar(bytes);
            assert_eq!(phi_lookup(&tables, bytes), expected, "basis bit {bit}");
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            assert_eq!(super::phi_lookup_neon(&tables, bytes), expected);
        }
        for _ in 0..256 {
            let val = u128::from(next()) | (u128::from(next()) << 64);
            let bytes = val.to_le_bytes();
            let expected = scalar(bytes);
            assert_eq!(phi_lookup(&tables, bytes), expected);
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            assert_eq!(super::phi_lookup_neon(&tables, bytes), expected);
            #[cfg(any(
                target_arch = "x86_64",
                all(
                    target_arch = "aarch64",
                    target_feature = "neon",
                    target_feature = "aes",
                    target_endian = "little"
                )
            ))]
            {
                use super::PreparedFactor;
                use jolt_field::F128;

                let a = F128::from_raw(val);
                let b = F128::from_raw(u128::from(next()) | (u128::from(next()) << 64));
                let c = F128::from_raw(u128::from(next()) | (u128::from(next()) << 64));
                let d = F128::from_raw(u128::from(next()) | (u128::from(next()) << 64));
                let e = F128::from_raw(u128::from(next()) | (u128::from(next()) << 64));
                let pf = PreparedFactor::new(a);
                let pf2 = PreparedFactor::new(c);
                assert_eq!(pf.mul(b), a * b);
                assert_eq!(pf.mul_add(c, b), c + a * b);
                assert_eq!(
                    PreparedFactor::mul_add2(b, pf, d, pf2, e),
                    b + a * d + c * e
                );
                for len in [0usize, 1, 2, 3, 5] {
                    let src: Vec<F128> = (0..len)
                        .map(|_| F128::from_raw(u128::from(next()) | (u128::from(next()) << 64)))
                        .collect();
                    let mut dst: Vec<F128> = (0..len)
                        .map(|_| F128::from_raw(u128::from(next()) | (u128::from(next()) << 64)))
                        .collect();
                    let expected: Vec<F128> =
                        dst.iter().zip(&src).map(|(&acc, &x)| acc + a * x).collect();
                    pf.mul_add_slice(&mut dst, &src);
                    assert_eq!(dst, expected, "mul_add_slice len={len}");
                }
            }
        }
    }
}
