//! Prover algorithms for the binary-field RV64I bit-table commitment scheme.
//! Shared protocol geometry and validation belong to `binary_jolt_verifier::whir`.
//!
//! # Release builds
//!
//! x86-64 CI and release builds require AVX2 and PCLMULQDQ. The Rust CI jobs set
//! `RUSTFLAGS` for x86-64 builds, and the root README gives the flags to set for release builds.
//! The binary can fault with an illegal instruction on an older CPU that lacks either feature.
//!
//! `arch` enables SIMD Keccak, Merkle hashing, proof of work, the AVX2 Phi byte-table lookup,
//! and on Linux x86_64 page prefaulting. `RUSTFLAGS` selects the field kernels with or without
//! `arch`.
//!
//! - x86_64 release floor: `-C target-feature=+avx2,+pclmulqdq`.
//!   Append `,+vpclmulqdq` for vector field products and `,+gfni` for GFNI reduction.
//! - x86_64 AVX-512: `-C target-feature=+avx512f,+pclmulqdq` selects eight-lane Keccak.
//! - aarch64: `-C target-feature=+aes` selects PMULL field kernels; NEON hashing is default.
//!   `-C target-feature=+aes,+sha3` selects SHA3 Keccak.
//!
//! An unflagged `aarch64-unknown-linux-gnu` build uses portable field arithmetic and
//! retains NEON hashing with `arch`. `aarch64-apple-darwin` enables AES, SHA-3, and NEON by default.

#![deny(unsafe_code)]

#[cfg(feature = "arch")]
#[expect(
    unsafe_code,
    reason = "architecture intrinsics are confined to this module"
)]
mod arch;
#[forbid(unsafe_code)]
pub mod backend;
#[forbid(unsafe_code)]
pub mod bridge;
#[forbid(unsafe_code)]
pub mod commit;
#[forbid(unsafe_code)]
mod induce;
#[forbid(unsafe_code)]
pub mod levels;
#[forbid(unsafe_code)]
pub mod measure;
#[forbid(unsafe_code)]
pub mod merkle;
#[forbid(unsafe_code)]
pub mod ntt;
#[forbid(unsafe_code)]
pub mod open;
#[forbid(unsafe_code)]
pub mod opening_search;
mod parallel;
pub use parallel::{
    advise_large_buffer, par_collect_arc, par_concat_into, par_copy_arc, release_large_slabs,
};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[expect(
    unsafe_code,
    reason = "uses Linux madvise on complete allocation pages"
)]
mod prefault;
#[forbid(unsafe_code)]
pub mod query;
#[forbid(unsafe_code)]
mod rounds;
mod sample;
#[forbid(unsafe_code)]
mod static_opening;

#[forbid(unsafe_code)]
pub mod snapshot;
