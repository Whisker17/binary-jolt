//! Single-state and lane-transposed Keccak-f[1600] permutations.
#![cfg_attr(not(feature = "std"), no_std)]
#![deny(missing_docs)]
#![warn(
    clippy::match_same_arms,
    clippy::fn_params_excessive_bools,
    clippy::struct_excessive_bools,
    clippy::unnecessary_wraps
)]

use keccak::Keccak;

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little",
    any(test, not(target_feature = "sha3"))
))]
mod arm;
#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little",
    any(target_feature = "sha3", feature = "std")
))]
mod arm_sha3;
#[cfg(all(
    target_arch = "x86_64",
    target_endian = "little",
    any(
        all(not(target_feature = "avx512f"), target_feature = "avx2"),
        all(not(target_feature = "avx512f"), feature = "std"),
        all(test, feature = "std")
    )
))]
mod x86;
#[cfg(all(
    target_arch = "x86_64",
    target_endian = "little",
    any(target_feature = "avx512f", feature = "std")
))]
mod x86_avx512;

#[cfg(any(
    test,
    all(
        target_arch = "x86_64",
        target_endian = "little",
        not(any(target_feature = "avx2", target_feature = "avx512f"))
    ),
    not(any(
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ),
        all(target_arch = "x86_64", target_endian = "little"),
    )),
))]
mod scalar;

/// Number of independent permutations in one native vector.
#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
pub const VECTOR_LEN: usize = 2;

/// Number of independent permutations in one native vector.
#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
pub const VECTOR_LEN: usize = 8;

/// Number of independent permutations in one native vector.
#[cfg(not(any(
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ),
    all(target_arch = "x86_64", target_endian = "little"),
)))]
pub const VECTOR_LEN: usize = 1;

/// Permute every column independently, selecting the fastest available ISA backend
/// statically or via runtime CPU feature detection under `std`.
#[inline]
pub fn permute(state: &mut [[u64; VECTOR_LEN]; 25]) {
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        #[cfg(target_feature = "sha3")]
        // SAFETY: `target_feature = "sha3"` is statically enabled.
        unsafe {
            arm_sha3::permute(state);
        }
        #[cfg(not(target_feature = "sha3"))]
        {
            #[cfg(feature = "std")]
            if std::arch::is_aarch64_feature_detected!("sha3") {
                // SAFETY: runtime CPUID confirmed ARMv8.2-SHA3 support.
                unsafe {
                    arm_sha3::permute(state);
                }
                return;
            }
            arm::permute(state);
        }
    }
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        #[cfg(target_feature = "avx512f")]
        // SAFETY: `target_feature = "avx512f"` is statically enabled.
        unsafe {
            x86_avx512::permute(state);
        }
        #[cfg(not(target_feature = "avx512f"))]
        {
            #[cfg(feature = "std")]
            if std::arch::is_x86_feature_detected!("avx512f") {
                // SAFETY: runtime CPUID confirmed AVX-512F support.
                unsafe {
                    x86_avx512::permute(state);
                }
                return;
            }
            #[cfg(target_feature = "avx2")]
            // SAFETY: `target_feature = "avx2"` is statically enabled.
            unsafe {
                x86::permute_x8(state);
            }
            #[cfg(not(target_feature = "avx2"))]
            {
                #[cfg(feature = "std")]
                if std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: runtime CPUID confirmed AVX2 support.
                    unsafe {
                        x86::permute_x8(state);
                    }
                    return;
                }
                scalar::permute_many(state);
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
        scalar::permute_many(state);
    }
}

/// Apply the 24 rounds of Keccak-f[1600] to one state in lane order.
pub fn permute_one(state: &mut [u64; 25]) {
    Keccak::new().with_f1600(|f1600| f1600(state));
}

#[cfg(test)]
mod tests;
