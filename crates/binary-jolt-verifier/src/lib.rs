//! An experiment in RV64I hash-based Jolt over binary fields.
//! Identifiers and points define the protocol geometry; claims hold symbolic
//! relations, stages hold concrete relations, and public data comes from checked
//! statements and preprocessing. Commitment, proof, and transcript modules own
//! the verifier boundary. Points and indices are least-significant-bit first;
//! sum-check binds low to high, with columns before cycles in the Bits table.

#![cfg_attr(not(test), forbid(unsafe_code))]
#![cfg_attr(test, deny(unsafe_code))]
#![expect(
    non_snake_case,
    reason = "protocol dimensions retain their mathematical names"
)]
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

macro_rules! record {
    ($method:ident($($arg:expr),* $(,)?)) => {
        #[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
        $crate::test_utils::dump::record(|dump| dump.$method($($arg),*))
    };
}

/// Marks a Merkle root that the caller has just absorbed into a transcript.
macro_rules! absorbed_root {
    ($root:expr) => {
        #[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
        $crate::test_utils::merkle_roots::absorbed($root)
    };
}

pub mod admission;
pub mod advice;
pub mod bitz;
pub mod chains;
pub mod claims;
pub mod commitment;
pub mod error;
mod field;
pub mod format;
pub mod grinding;
pub mod hash_suite;
pub mod hosting;
pub mod ids;
pub mod join;
pub mod key;
pub mod native_nonce;
#[cfg(feature = "node-row-profile")]
pub mod node_row_profile;
pub mod points;
pub mod preprocessing;
pub mod program;
pub mod proof;
pub mod public;
mod sponge;
pub mod stages;
pub mod statement;
pub mod sumcheck;
#[cfg(feature = "test-utils")]
pub mod test_utils;
pub mod transcript;
pub mod verifier;
pub mod whir;

pub mod certified_advice;
pub mod continuation;
pub mod snapshot;

pub use hash_suite::{HashSuite, SuiteHasher};
