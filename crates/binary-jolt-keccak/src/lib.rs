//! Caller-owned transcript wrapper for the Binary Jolt Keccak GKR reduction.
//!
//! The reduction and its transcript use `jolt_field::F128`, Binary Jolt’s
//! polynomial-basis field.
#![forbid(unsafe_code)]
#![warn(
    clippy::match_same_arms,
    clippy::fn_params_excessive_bools,
    clippy::struct_excessive_bools,
    clippy::unnecessary_wraps
)]

pub mod census;

#[cfg(test)]
#[path = "../rv-census/entropy.rs"]
mod census_entropy;

pub mod nonce;
mod schedule;
mod wrapper;

#[cfg(feature = "prover")]
pub use binary_jolt_keccak_gkr::{
    rmfe_embedding, BackendError, CpuBackend, LayerChallenge, ProverBackend, ProvingClaim,
    RoundEvaluations,
};
#[cfg(feature = "prover")]
pub use binary_jolt_keccak_gkr::{BoundaryView, ProveError, Witness};
pub use binary_jolt_keccak_gkr::{
    Challenger, Claims, Opening, OutputClaim, Shape, VerificationClaim, VerifierError,
    MAX_PRODUCT_DRAWS,
};
pub use schedule::{
    difficulty, event_schedule, event_schedule_with_ticks, Action, ChallengeRow, Event,
    EventSchedule, Phase, PRODUCT_CHALLENGE_SET,
};
#[cfg(feature = "prover")]
pub use wrapper::{
    cpu_error, gkr_schedule, gkr_schedule_with_ticks, prove, prove_ticked_tail, prove_with_backend,
    prove_with_backend_stream, BackendProofError,
};
pub use wrapper::{
    verify, verify_head, verify_head_stream, verify_stream, verify_tail, Adapter, Error,
    PermutationStatement, Proof, StreamReader, WRAPPER_LABEL,
};
