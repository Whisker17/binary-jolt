//! Number-theoretic primitives for BitZ integer proofs
//! (the prime sampler of `docs/book/src/a-bitz-tables.md`).
//!
//! BitZ proves integer equations over a prime field F_q whose modulus q is
//! sampled per proof. This crate holds the parts of that contract that do not
//! depend on the transcript: [`field`] provides Montgomery arithmetic under a
//! runtime modulus, where a [`Residue<'q>`] is an element of the proof's F_q
//! branded to its [`ProofPrime<'q>`], [`primality`] provides trial
//! division and the strong-probable-prime test, and [`sample`] provides
//! unbiased rejection sampling from a caller-supplied bit source. The
//! transcript-driven prime sampler and the integer PIOP build on these and live
//! elsewhere.
//!
//! No arithmetic here is constant-time. Every value this crate handles in the
//! protocol (the modulus, primality bases, F_q challenges and messages) is public.
//!
//! A modulus chosen at proof time meets the workspace field stack through a
//! per-thread lease. jolt-algebra's `Ring` and `Field` need context-free
//! `one`, `from_u64` and operators, which a 16-byte residue can provide only
//! by finding q somewhere other than in the element. [`Modulus::with_lease`]
//! installs q for the current thread and brands the closure's residues, and
//! the native `LeasePool` extends the lease to a rayon pool. Under a lease, `Residue<'q>`
//! implements `Field`, `WithAccumulator`, `Fold` and jolt-transcript's
//! `RuntimePrimeChallenge`, so jolt-poly and jolt-sumcheck run over F_q
//! unchanged. Hot kernels bypass the lease: they hold a [`ProofPrime`] and
//! run lazily reduced arithmetic through [`ProofPrime::run_lazy`].
//! `CanonicalEncoding` stays out of reach, since it needs `'static` and
//! compile-time modulus constants.
#![forbid(unsafe_code)]
#![deny(
    clippy::indexing_slicing,
    clippy::get_unwrap,
    clippy::string_slice,
    clippy::fallible_impl_from,
    clippy::mem_forget,
    clippy::exit,
    clippy::panic_in_result_fn,
    clippy::let_underscore_must_use,
    clippy::host_endian_bytes,
    clippy::wildcard_enum_match_arm
)]
#![warn(
    clippy::match_same_arms,
    clippy::fn_params_excessive_bools,
    clippy::struct_excessive_bools,
    clippy::unnecessary_wraps
)]

pub mod field;
mod montgomery;
pub mod primality;
pub mod sample;

#[cfg(not(target_os = "zkvm"))]
pub use field::LeasePool;
pub use field::{
    with_modulus, CanonicalReduction, EncodingError, FoldCtx, GenericReduction, InversionError,
    LazyKernel, LazyOps, LazyResidue, LeaseError, LengthMismatch, Modulus, ModulusError,
    ProductSum, ProofPrime, ProthReduction, Reduction, Residue, ResidueAccumulator, ResidueSum,
    LAZY_MODULUS_BOUND, MIN_MODULUS,
};
pub use primality::{
    is_strong_probable_prime, smallest_small_prime_factor, strong_probable_prime, PrimalityError,
    SMALL_PRIMES, TRIAL_DIVISION_BOUND,
};
pub use sample::{range_bits, sample_below, BitSource, SampleError, MAX_SAMPLE_ATTEMPTS};
